# atomforge-tace

An [atomforge](https://github.com/atomfg/atomforge) model plugin for the
[TACE/TECE](https://github.com/xvzemin/tace) foundation interatomic potentials
(Tensor Atomic Cluster Expansion, Edge Cluster Expansion).

```python
from atomforge_tace import TACE

model = TACE()                            # TACE-OAM-7M
model = TACE(model="TECE-OAM-RRA-1.0")    # the largest and most accurate
```

Model kind: `tace`. Properties: energy, forces, stress. Resources: cpu (f32,
f64), cuda (f32, f64), mps (f32).

## Spec

| Field | Values | Default |
|---|---|---|
| `model` | `TACE-OAM-7M`, `TACE-OMat24-7M`, `TACE-OAM-L`, `TACE-OMat24-L`, `TECE-OAM-RRA-1.0`, `TECE-OMat24-RRA-1.0` | `TACE-OAM-7M` |
| `matmul_precision` | `"highest"`, `"high"` (TF32; applied only on cuda with f32) | `"highest"` |
| `environment_profile` | `"tested"`, `"latest"` | `"tested"` |

## Layout

```
src/atomforge_tace/
├── spec.py          # TACE spec: checkpoint, matmul precision (host)
├── definitions.py   # kind, supported properties, resources, metadata (host)
├── environment.py   # worker environment: tace and its pins (host)
├── resources.py     # atomforge resource names -> torch device, dtype, matmul precision
├── weights.py       # checkpoint files and the Hugging Face revisions they are pinned to
├── executor.py      # runs tace's ASE calculator; the only module importing tace/torch
└── manifest.py      # target of the entry point
tests/
├── test_contracts.py     # the atomforge-testing contracts
├── test_contracts/       # recorded references (tace-{molecule,slab,bulk}.npz)
├── test_resources.py     # resource translation, host only
├── test_weights.py       # checkpoint files and revision pins, host only
├── tace_values.py        # computes tace_values.json with tace directly
└── test_tace_values.py   # atomforge's results against tace_values.json
```

## Run the tests

```bash
uv run pytest                                              # wiring
uv run pytest --atomforge-environment                      # + worker env resolves
uv run pytest --atomforge-runtime                          # + runs the model
uv run pytest --atomforge-environment --atomforge-runtime --atomforge-mps   # Apple silicon
```

The runtime tests in `test_tace_values.py` load every checkpoint the spec
offers: the first run downloads about 3.3 GB into the Hugging Face cache
(`~/.cache/huggingface`).

To regenerate `tests/tace_values.json` (only after changing the `tested` pins):

```bash
uv run --isolated --no-project --python 3.12 \
    --with tace==0.2.4 --with torch==2.15.0 --with numpy==2.5.4 \
    --with e3nn==0.6.0 --with torch-geometric==2.8.1 \
    --with matscipy==1.3.1 --with ase==3.29.0 --with huggingface-hub==2.4.0 \
    python tests/tace_values.py
```

## Model notes

Researched against tace 0.2.4 (PyPI, 2026), its source, the
[documentation](https://tace.readthedocs.io/en/latest/) and the Hugging Face
repository [xvzemin/tace-foundations](https://huggingface.co/xvzemin/tace-foundations).

**Package.** Distribution `tace` on PyPI, newest 0.2.4, a pure-Python wheel
(`requires-python >=3.9`). Requires `torch>=2.4`, `torch_geometric>=2.4`,
`e3nn>=0.4.4`, `ase`, `matscipy`, `lmdb`, `lightning`, `hydra-core`,
`huggingface_hub` and others. `matscipy` (1.3.1) and `lmdb` (3.0.0) have
wheels up to CPython 3.14 only, so the `latest` profile is capped at
`<3.15`. Optional extras (cuEquivariance, OpenEquivariance, torch-dftd for D3,
...) are not installed by this plugin.

**Loading.** `tace.interface.ase.TACEAseCalc(name, dtype=..., device=...)`
([ASE guide](https://tace.readthedocs.io/en/latest/guide/ase.html)), which calls
`tace.lightning.load_tace`. Names are the keys of
`tace.foundations.tace_foundations`; it also accepts a file path. Weights
download from Hugging Face (xvzemin/tace-foundations) without an account
(licence CC BY 4.0). tace itself always takes the repository's `main`
revision, so this plugin downloads the file itself (`weights.py`, with
`huggingface_hub`) and passes tace the path: the `tested` profile at a fixed
commit, `latest` at `main`. A re-upload of a checkpoint therefore shows up
only in the `latest` reference tests.

**Checkpoints offered.** The
[foundation-model page](https://tace.readthedocs.io/en/latest/guide/foundation.html)
lists which tace version each checkpoint needs. The spec offers those marked
`>=0.2.0`: TACE-OAM-7M, TACE-OMat24-7M, TACE-OAM-L, TACE-OMat24-L,
TECE-OAM-RRA-1.0, TECE-OMat24-RRA-1.0. Left out: TACE-OMat24-RRA-1.0 and
TACE-OAM-RRA-Preview (`==0.2.0`), and the TACE-v1-* checkpoints (`==0.1.0`).
OMat24 checkpoints are trained on OMat24; OAM checkpoints are then trained on
sAlex and MPtrj (PBE/PBE+U). All six were inspected: each has one fidelity
head, `target_property = [energy, forces, stress]`, cutoff 6 Å, float32
weights and the same 89 elements.

**TACE-OMat24-L file name.** tace 0.2.4's registry requests
`TACE-OMat24-L.pt`, but the file on Hugging Face is `TACE-OMAT24-L.pt` (the
registry's download returns 404). `weights.py` names the actual files, so the
plugin is not affected.

**Calling.** The executor builds `TACEAseCalc` on the cpu at the requested
dtype, moves the model to the requested device, and calls
`calculate(atoms, ...)`. The calculator's device table has no `mps` entry, which
is why the model is moved after construction. One forward and backward pass
yields energy, forces and stress.

**Outputs and units.** Energy (eV), forces (eV/Å) and stress (eV/Å³) as a 3×3
tensor. In `tace/models/adapter.py` forces are `-dE/dpositions` and the virial
`-dE/dstrain` (symmetric displacement), and `stress = -virial/V`
(`tace/models/utils.py`): ASE's convention, positive under tension. Checked
by central finite differences of the energy under strain on rattled fcc Cu
(xx and yz components agree to 1e-10 eV/Å³). The calculator applies no
energy corrections at inference (the `apply_wtc_u_shift` utility is used in
training only), so the energy is the model's total energy, including its
per-element reference energies.

**Stress of non-periodic structures.** tace returns a zero stress
placeholder for structures without periodic directions or with a singular
cell. The executor raises a `ValueError` when stress is requested for a
structure that is not periodic in all three directions.

**Forces.** Conservative: autograd gradients of the energy (above). The
foundation checkpoints have no direct-force heads (`direct_forces` is not a
target). Hence `ModelPhysics(conservative_forces=True)`.

**Symmetry.** O(3)-equivariant by construction: all six checkpoints load as
tace's e3nn-based spherical-tensor model (`tace.models._e3nn`), built from
Clebsch-Gordan tensor products (plus radial rotary attention for TECE)
([arXiv:2509.14961](https://arxiv.org/abs/2509.14961),
[arXiv:2607.10664](https://arxiv.org/abs/2607.10664)). The energy depends on
interatomic vectors only, so it is translation invariant. Hence
`ModelPhysics(rotation_invariant=True, translation_invariant=True)`. Checked
outside atomforge in float64 for TACE-OAM-7M, TACE-OAM-L and TECE-OAM-RRA-1.0:
under a rigid rotation the energy of ethanol changes by < 5e-14 eV, the forces
rotate to within 1.1e-13 eV/Å, and the stress of rotated bulk Si to within
3e-15 eV/Å³. The contracts confirm it for TACE-OAM-7M.

**Inputs.** Periodic, partly periodic and non-periodic structures (the
matscipy neighbour list handles all). Elements: Z = 1–83 and 89–94 (the
OMat24 set). tace fails with an obscure indexing error for any other element;
the executor raises a clear `ValueError` instead. No charge or spin input: the
foundation checkpoints have no embedding properties. `StructureData.charge`
and `spin_multiplicity` are ignored.

**Per-atom energies and magnetic moments.** Not available from these
checkpoints: tace has no per-atom energy output, and magnetic moments need
the magnetic (mTACE) models, which are not foundation models. Not declared.

**Resources.** Plain PyTorch, no compiled kernels in the default path.
- cpu: f32 and f64 (`load_tace` casts the float32 weights to the requested
  dtype). Tested.
- mps: f32 (torch has no float64 on MPS). Tested on Apple silicon: agrees
  with cpu f64 to 3e-6 eV/Å in the forces.
- cuda: f32 and f64. tace's primary target; **not run by this plugin's
  author** (no NVIDIA GPU available).
- rocm: not declared (not run on AMD).
- Optional accelerations (cuEquivariance, OpenEquivariance, EquiTriton,
  torch.compile, EQX) are off; they are opt-in environment variables in tace
  and need extra packages.

**Global state.** `load_tace` calls `tace.utils.env.set_tf32()`, which sets
`torch.backends.cuda.matmul.allow_tf32` (to False unless the environment
variable `TACE_USE_TF32=1`) and does not restore it. Model construction sets
and restores the default dtype. The executor sets the float32 matmul precision
(`"highest"`, or `"high"` on cuda/f32 if the spec asks) and the default dtype
around every `compute`, and restores them afterwards. `CACHE_DIR`
(`~/.cache/tace`) is created when tace is imported.

**Files outside the environment.** The checkpoints, 29 MB to 900 MB each, in
the Hugging Face cache (`~/.cache/huggingface`); `~/.cache/tace` is created
when tace is imported.

**Spec choices not offered.** D3 dispersion (`add_dispersion`, needs
torch-dftd), the fidelity index (every foundation checkpoint has a single
fidelity), the neighbour-list backend (matscipy default; changes speed, not
results), and the optional acceleration kernels.

## Licences

This plugin is licensed under the Apache License 2.0 (see `LICENSE`). It does
not include the model's code or weights: the worker environment installs the
model's packages, and the plugin downloads the weights, each under its own
terms.

- Code: tace, MIT
  ([LICENSE.md](https://github.com/xvzemin/tace/blob/main/LICENSE.md); the
  PyPI release declares no licence).
- Weights: the checkpoints in
  [xvzemin/tace-foundations](https://huggingface.co/xvzemin/tace-foundations)
  are under CC BY 4.0, which requires attribution: cite the TACE paper
  ([arXiv:2509.14961](https://arxiv.org/abs/2509.14961)), and for TECE
  [arXiv:2607.10664](https://arxiv.org/abs/2607.10664).
