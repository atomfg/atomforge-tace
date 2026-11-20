from contextlib import contextmanager

from atomforge_core.model.executor import ModelExecutor
from atomforge_core.model.result import ModelResult
from atomforge_core.property import Property
from atomforge_core.resources.resource_models import ResolvedResources
from atomforge_core.structure import StructureData

from atomforge_tace.resources import matmul_precision, torch_device, torch_dtype
from atomforge_tace.spec import TACE

# tace 0.2.4's registry points TACE-OMat24-L at "TACE-OMat24-L.pt", but the file
# on Hugging Face is "TACE-OMAT24-L.pt" (the resolve URL is case sensitive and
# returns 404). The TACE docs say to place a manually downloaded checkpoint in
# tace's cache under the registry's file name; this does exactly that.
_HF_REPO = "xvzemin/tace-foundations"
_HF_FILENAME_FIXES = {"TACE-OMat24-L": "TACE-OMAT24-L.pt"}


def _ensure_checkpoint(name: str) -> None:
    if name not in _HF_FILENAME_FIXES:
        return
    import shutil
    from pathlib import Path
    from urllib.parse import urlparse

    from huggingface_hub import hf_hub_download
    from tace.foundations.download_link import OAM_SERIES
    from tace.utils._global import CACHE_DIR

    target = Path(CACHE_DIR) / Path(urlparse(OAM_SERIES[name]).path).name
    if target.exists():
        return
    path = hf_hub_download(
        repo_id=_HF_REPO, filename=_HF_FILENAME_FIXES[name], cache_dir=CACHE_DIR
    )
    shutil.copy2(path, target)


class TACEExecutor(ModelExecutor[TACE]):
    """Runs a TACE foundation model through tace's own ASE calculator.

    Only this module imports tace and torch, and only inside methods.
    """

    def __init__(self, spec: TACE, resolved_resources: ResolvedResources) -> None:
        super().__init__(spec, resolved_resources)
        import torch
        from tace.interface.ase import TACEAseCalc

        self._torch = torch
        self.device = torch.device(torch_device(resolved_resources))
        self.dtype = getattr(torch, torch_dtype(resolved_resources))
        self._matmul_precision = matmul_precision(
            resolved_resources, spec.matmul_precision
        )

        _ensure_checkpoint(spec.model)
        # tace's device table (tace.utils._global.DEVICE) has no "mps" entry,
        # so the calculator is built on the cpu and then moved. calculate()
        # sends each batch to calc.device.
        calc = TACEAseCalc(spec.model, dtype=torch_dtype(resolved_resources), device="cpu")
        if self.device.type != "cpu":
            calc.model = calc.model.to(self.device)
            calc.device = self.device
        self._calc = calc
        # Elements the checkpoint was trained on (OMat24: Z = 1-83, 89-94).
        # tace itself fails with an obscure indexing error on any other.
        self._elements = frozenset(int(z) for z in calc.element.zs)

    @contextmanager
    def _process_state(self):
        # Loading calls tace.utils.env.set_tf32(), which sets
        # torch.backends.cuda.matmul.allow_tf32 process-wide and does not
        # restore it. Set the matmul precision (and the default dtype, which
        # tace code may rely on when it creates tensors) around every compute,
        # and restore them afterwards: other sessions share this worker.
        torch = self._torch
        old_precision = torch.get_float32_matmul_precision()
        old_dtype = torch.get_default_dtype()
        torch.set_float32_matmul_precision(self._matmul_precision)
        torch.set_default_dtype(self.dtype)
        try:
            yield
        finally:
            torch.set_default_dtype(old_dtype)
            torch.set_float32_matmul_precision(old_precision)

    def compute(
        self, structure: StructureData, properties: frozenset[Property]
    ) -> ModelResult:
        import numpy as np
        from ase import Atoms

        if Property.STRESS in properties and not all(structure.pbc):
            raise ValueError(
                "tace: stress is defined only for fully periodic structures "
                f"(pbc={structure.pbc}). TACE returns a zero placeholder otherwise."
            )

        unsupported = sorted(set(structure.numbers) - self._elements)
        if unsupported:
            raise ValueError(
                f"tace: {self.spec.model} does not support atomic numbers "
                f"{unsupported}; it covers Z = {sorted(self._elements)}."
            )

        atoms = Atoms(**structure.to_ase_dict())
        with self._process_state():
            # Computes every target of the checkpoint (energy, forces, stress)
            # in one forward and backward pass.
            self._calc.calculate(atoms, ["energy", "forces", "stress"])
        results = self._calc.results

        forces = stress = None
        if Property.FORCES in properties:
            forces = np.array(results["forces"], dtype=np.float64)
        if Property.STRESS in properties:
            # A 3x3 tensor, (1/V) dE/d(strain): ASE's sign convention.
            stress = np.array(results["stress"], dtype=np.float64).reshape(3, 3)
        return ModelResult(
            energy=float(results["energy"]), forces=forces, stress=stress
        )
