"""Compute reference values with tace's own ASE calculator, outside atomforge.

Run in a scratch environment with the plugin's "tested" pins, e.g.

    uv run --isolated --no-project --python 3.12 \
        --with tace==0.2.4 --with torch==2.15.0 --with numpy==2.5.4 \
        --with e3nn==0.6.0 --with torch-geometric==2.8.1 \
        --with matscipy==1.3.1 --with ase==3.29.0 --with huggingface-hub==2.4.0 \
        python tests/tace_values.py

It writes tests/tace_values.json, which tests/test_tace_values.py compares
with atomforge's single points. Values are computed on the cpu in float64
through the documented calculator (TACEAseCalc, atoms.get_potential_energy,
get_forces, get_stress), independently of the plugin's executor.
"""

import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
from ase.build import bulk, molecule

CHECKPOINTS = [
    "TACE-OAM-7M",
    "TACE-OMat24-7M",
    "TACE-OAM-L",
    "TACE-OMat24-L",
    "TECE-OAM-RRA-1.0",
    "TECE-OMat24-RRA-1.0",
]

# tace 0.2.4's registry asks Hugging Face for TACE-OMat24-L.pt, which is
# TACE-OMAT24-L.pt there. Place it where tace looks, as the TACE docs describe.
def _load_weights_module():
    """The plugin's weights.py, loaded by path: the package's __init__ needs
    atomforge, which this script's environment does not have."""
    import importlib.util

    path = Path(__file__).parents[1] / "src" / "atomforge_tace" / "weights.py"
    spec = importlib.util.spec_from_file_location("atomforge_tace_weights", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def checkpoint_file(name):
    """The checkpoint the plugin's `tested` profile uses: the same file, at the
    same Hugging Face commit."""
    return _load_weights_module().checkpoint_path(name, "tested")


def structures():
    ethanol = molecule("CH3CH2OH")
    ethanol.rattle(0.05, seed=3)
    ethanol.center(vacuum=6.0)
    ethanol.pbc = False

    cu = bulk("Cu", "fcc", a=3.63, cubic=True)
    cu.rattle(0.05, seed=1)

    # Non-cubic, two elements, strained: gives off-diagonal stress.
    nacl = bulk("NaCl", "rocksalt", a=5.6)
    nacl.set_cell(nacl.cell @ np.array([[1.0, 0.02, 0.0], [0.0, 0.99, 0.01], [0.0, 0.0, 1.03]]), scale_atoms=True)
    nacl.rattle(0.05, seed=2)
    return {"ethanol": ethanol, "cu_fcc": cu, "nacl_strained": nacl}


def main(out_path):
    from tace.interface.ase import TACEAseCalc

    structs = structures()
    out = {
        "versions": {p: version(p) for p in ("tace", "torch", "numpy", "e3nn", "torch_geometric", "matscipy", "ase")},
        "dtype": "float64",
        "device": "cpu",
        "structures": {
            name: {
                "numbers": a.numbers.tolist(),
                "positions": a.positions.tolist(),
                "cell": a.cell.array.tolist(),
                "pbc": a.pbc.tolist(),
            }
            for name, a in structs.items()
        },
        "values": {},
    }
    for checkpoint in CHECKPOINTS:
        calc = TACEAseCalc(checkpoint_file(checkpoint), dtype="float64", device="cpu")
        values = {}
        for name, atoms in structs.items():
            atoms = atoms.copy()
            atoms.calc = calc
            entry = {
                "energy": float(atoms.get_potential_energy()),
                "forces": atoms.get_forces().tolist(),
            }
            if atoms.pbc.all():
                entry["stress"] = atoms.get_stress(voigt=False).tolist()
            values[name] = entry
        out["values"][checkpoint] = values
        del calc
    Path(out_path).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("tace_values.json"))
