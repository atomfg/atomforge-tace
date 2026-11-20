# Trial report: atomforge-tace

The plugin `atomforge-tace` (package `atomforge_tace`, model kind `tace`) wraps
the TACE/TECE foundation models from tace 0.2.4. Final run on an Apple-silicon
Mac:

```
uv run pytest --atomforge-environment --atomforge-runtime --atomforge-mps -rs
160 passed, 70 skipped in 33.65s
```

The environment gate also passes with the CPU-only torch index that CI uses
(`UV_INDEX=https://download.pytorch.org/whl/cpu`). Nothing has run on CUDA or
ROCm.

## 1. Report

### Declarations and evidence

Full notes with links are in README.md, under "Model notes".

| Declaration | Value | Evidence |
|---|---|---|
| Supported properties | energy, forces, stress | Each of the six checkpoints stores `target_property = [energy, forces, stress]`; I loaded all six to check. `TACEAseCalc` returns all three. |
| Not declared | energies, magmoms | tace has no per-atom energy output (`tace/dataset/quantity.py`, `PROPERTY`). Magnetic moments need the mTACE models, which are not foundation models. |
| Accelerators and precisions | cpu: f32, f64; cuda: f32, f64; mps: f32 | cpu and mps were run by the contracts and by `test_tace_values.py`. cuda is **declared without having run** (see open questions). rocm is not declared. |
| `ModelPhysics(conservative_forces=True)` | | `tace/models/adapter.py`: forces are `-dE/dpositions`, the virial is `-dE/dstrain`, and `stress = -virial/V` (`tace/models/utils.py`). A finite difference of the energy under strain matches the stress to 1e-10. |
| `rotation_invariant=True`, `translation_invariant=True` | | Every checkpoint loads as tace's e3nn spherical-tensor model (Clebsch-Gordan tensor products; arXiv:2509.14961, 2607.10664). Outside atomforge in float64, for 7M, L and TECE: a rigid rotation changes the energy by < 5e-14 eV, and forces and stress rotate within 1e-13. |
| `physics_structures` | defaults (molecule, slab, bulk) | Handles periodic and non-periodic systems. |
| Environment profiles | `tested`: Python 3.12; tace 0.2.4, torch 2.15.0, numpy 2.5.4, e3nn 0.6.0, torch-geometric 2.8.1, matscipy 1.3.1, ase 3.29.0. `latest`: Python `>=3.12,<3.15`; tace, torch, numpy lower bounds | The cap exists because matscipy 1.3.1 and lmdb 3.0.0 have wheels only up to cp314; their sdists need a C compiler. |
| Spec | `model` (6 checkpoints, default `TACE-OAM-7M`), `matmul_precision` (`highest`/`high`) | The TACE docs' version table lists the checkpoints marked `>=0.2.0`. |

Behaviour I added, each covered by a test in `tests/test_tace_values.py`:

- **Stress on a structure that is not fully periodic raises `ValueError`.** tace itself silently returns zeros.
- **An unsupported element raises a clear `ValueError`.** The checkpoints cover Z = 1–83 and 89–94. For other elements tace fails with errors such as "Class values must be non-negative" or `IndexError`.
- **The `TACE-OMat24-L` download is fixed.** tace 0.2.4's registry asks for `TACE-OMat24-L.pt`, which returns HTTP 404. The file on Hugging Face is `TACE-OMAT24-L.pt`. The executor downloads that file and puts it where tace looks for it, which is the manual step the TACE docs prescribe.
- **The model reaches MPS by moving it after loading.** tace's device table has no `"mps"` entry, so the executor builds the calculator on the cpu and then moves the model.
- **Process-wide state is set around each compute.** The executor sets the float32 matmul precision and the default dtype before each compute and restores them afterwards. This is needed because `load_tace` calls `set_tf32()` and never restores it.

Independent check (skill step 4): `tests/tace_values.py` runs tace's own
`TACEAseCalc` with the tested pins on cpu in float64. It covers all six
checkpoints on ethanol, rattled fcc Cu and strained NaCl. `test_tace_values.py`
compares atomforge's results with those values:

- cpu f64, all checkpoints: absolute energy within 1e-10 eV/atom, forces within 1e-9, stress within 1e-11. All pass.
- cpu f32 and mps f32: within float32 round-off. Both pass.

The reference values are plausible: ethanol −5.16 eV/atom, Si −5.40 eV/atom,
Cu(111) slab −3.79 eV/atom.

### Skips (final run)

| Count | Reason | True? |
|---|---|---|
| 16 / 16 / 8 / 8 / 8 | `magmoms` / `energies` / `stress` / `forces` / `energy is not requested` | Yes. These are result-type tests parametrized over request sets that do not include that property. |
| 7 | `pass --atomforge-cuda to run` | Yes, there is no NVIDIA GPU. |
| 6 | `tace does not declare energies` | Yes. |
| 1 | `manifest does not declare task override executors` | Yes. |

### Deviations and limitations

- **CUDA is declared but untested.** It is tace's primary target, and the code path is plain torch.
- **Weights are not pinned to a revision.** tace downloads from the Hugging Face `main` revision. If the author re-uploads a checkpoint under the same name, the references would drift without any version change.
- **First use downloads up to about 900 MB per checkpoint.** It can exceed the worker init timeout (`ATOMFORGE_WORKER_INIT_TIMEOUT_S`). `test_tace_values.py` loads all six checkpoints, about 3.3 GB, which may be heavy for CI.
- **tace keeps two copies of each checkpoint** in `~/.cache/tace` (the Hugging Face cache and a copied `.pt` file). This is not redirected, as the skill instructs.
- **Not offered:**
  - D3 dispersion (needs torch-dftd)
  - the optional acceleration kernels (cuEquivariance, OpenEquivariance, compile)
  - the choice of neighbour-list backend
  - the fidelity index (every checkpoint has a single fidelity)
  - TACE-OMat24-RRA-1.0 and TACE-OAM-RRA-Preview: the docs say they need `tace==0.2.0`, although both checkpoints do load under 0.2.4
- **Charge and spin in `StructureData` are ignored.** The checkpoints take no such inputs.
- **`TACEAseCalc` always computes forces and stress,** even when only energy is requested. This costs one backward pass.

### Open questions for the maintainer (and what I decided)

1. **Kind name.** I chose `tace`. The legacy checkpoints are named "TACE-v1-…", so the current ones are implicitly v2, and `tace-v2` might suit the "include the generation" rule better. The kind also covers the TECE checkpoints.
2. **Declaring cuda without having run it.** I followed the template, which declares cuda. Should a plugin declare cuda before it has run on an NVIDIA GPU? The skill says this explicitly only for rocm.
3. **Working around the TACE-OMat24-L upstream bug in the plugin.** I kept the workaround (about 15 lines) because otherwise that checkpoint cannot be used with 0.2.4. The alternative is to drop the checkpoint until upstream fixes it. The bug should be reported upstream.
4. **Default checkpoint.** I chose `TACE-OAM-7M`, the docs' example. The best model is `TECE-OAM-RRA-1.0`, but it is 30× larger.
5. **Default precision.** For `precision=None` the plugin uses float32, the checkpoints' native dtype. The template defaulted to float64.
6. **Weights revision.** Should the plugin pin a Hugging Face revision, bypassing tace's registry, for reproducible references?

## 2. Process log (wrong turns and failures)

1. **The environment name clashed with a requirement.** I named the `EnvironmentSpec` `"tace"`, like the template's `"torch-lj"`. The environment gate failed with "your project depends on itself (tace>=0.2.4)", because atomforge uses that name as the uv project name. I renamed it to `atomforge-tace-worker` and left a comment.
2. **The `latest` profile failed under the CPU torch index.** uv picked the host's CPython 3.15, and markupsafe 3.0.3 on that index has no cp315 wheel. I found this with the CI-style check that the skill recommends. Checking PyPI showed the real constraint: matscipy and lmdb, which tace requires, also lack cp315 wheels. I capped `latest` at `<3.15` and named both packages in the comment.
3. **A wrong architecture claim.** My first README draft said the L checkpoints use the Cartesian TACE implementation. I based that on the checkpoint config (`atomic_basis: normal`, `product: coupled`) and the TACE README. Listing the modules of the loaded models showed that all checkpoints use `tace.models._e3nn`. I corrected the note and added a float64 rotation check for L and TECE.
4. **The TACE-OMat24-L download failed.** I found this while downloading every checkpoint to inspect its config. `curl -I` showed the filename case mismatch.
5. **Smaller slips:**
   - `Reference(kind="weights")` is not allowed. I read `metadata.py` before running the tests, so this did not cost a run.
   - In exploration, `calc.element.tolist()` failed: it is a `TorchElement`.
   - GitHub `main` differs from the 0.2.4 release (`utils.env` versus `utils._global`). I switched to reading the installed package rather than GitHub.
6. **The docs summary was incomplete.** It did not give `ModelManifestCase` field types and defaults. I read `atomforge_testing` in the project `.venv` instead.

None of the contract groups failed in the runtime gate. Rule 8 and the
resource translation were in place before the first runtime run.

## 3. Feedback on the skill

**What helped most**

- **"Rules":** the list of cheap wrong fixes. It made the order clear: evidence first, declaration second.
- **Step 1, "Research the model":** the checklist. It caught things I would have missed: global state (`set_tf32` without restore), stress on non-periodic structures (tace silently returns zeros), and the weights cache location.
- **Step 4, "Check the numbers independently":** the most valuable instruction. Comparing absolute energies for all six checkpoints gave real assurance that the contract references could not.
- **Step 3:** the per-group `-k` table and the instruction to write every run's output to a log file.
- **Step 3, gate 2:** the CI-style `UV_INDEX` environment check. It found a real problem.

**Missing or unclear**

- **Step 2 / environment factory: the environment `name` is undocumented.** Nothing says that the `EnvironmentSpec` name becomes a uv project name and must not equal any requirement. The template's `name="torch-lj"` invites `name="<kind>"`, which breaks exactly when the kind equals the package name (`tace`, and probably `mace`, `orb`, …). The diagnosis table (Environment section) should have a row for "project depends on itself".
- **Step 3, gate 2: the Python interpreter used for resolution is not explained.** `latest` (`>=3.12`) was resolved with the host's Python 3.15. I had to work out that the cap is about wheel availability on the newest CPython, not the CPU index. A line such as "the resolution uses the newest Python your constraint allows" would help.
- **Rule 5 / step 1 "Outputs": the default precision is not covered.** Nothing says what `precision=None` should mean. The template's `resources.py` maps it to float64, which is surprising for a float32-trained model.
- **Step 3, gate 5: the cuda rule is asymmetric.** The skill says to declare rocm only after running on AMD, but it is silent on declaring cuda without having run it. An unattended run on a Mac will always hit this.
- **Step 1 "Loading": no guidance on unpinned weights.** Nothing covers weight revisions, or what to do when an upstream registry is broken. Should the plugin work around it, or drop the variant?
- **Step 2 "Spec variants": testing many checkpoints is undecided.** The skill says to cover each variant in step 4 "if you can". It does not address large downloads in CI, for example whether to put heavy variants behind a marker.
- **Diagnosis, "Physics": rotation tests use the molecule only.** Nothing suggests checking equivariance of variants the contracts do not run. I did it by hand.

**Unnecessary or slightly off**

- **Step 3, table "references": `--force-regen`.** The table mentions it, but references are recorded in the same run.
- **SKILL.md "Read these when you need detail": the docs are thinner than the code.** The plugin-testing pages lack a field reference for `ModelManifestCase`, and the installed `atomforge_testing/model_manifest.py` was the better source. Point to it directly.

**Where the time went**

1. Researching tace: versions, the checkpoint registry, loading the six checkpoints, outputs, global state. This was about half the time.
2. Writing and running the independent-values script and its test.
3. The two environment-gate failures.

The contract runtime gates themselves were fast and passed on the first try.
