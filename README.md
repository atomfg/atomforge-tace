# atomforge-tace

An [atomforge](https://github.com/atomfg/atomforge) model plugin for the
[TACE/TECE](https://github.com/xvzemin/tace) foundation interatomic potentials
(Tensor Atomic Cluster Expansion, Edge Cluster Expansion).

```python
from atomforge_tace import TACE

model = TACE()                            # TACE-OAM-7M
model = TACE(model="TECE-OAM-RRA-1.0")    # the largest and most accurate
```

Model kind: `tace`.

Properties:

- energy
- forces
- stress

Resources:

- cpu: f32, f64
- cuda: f32, f64
- mps: f32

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

The [model notes](https://github.com/atomfg/atomforge-tace/blob/main/model_notes.md)
give the evidence behind each declaration: the package and its pins, how the
checkpoints are loaded and pinned, outputs and units, physics, supported
inputs, resources and global state.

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
