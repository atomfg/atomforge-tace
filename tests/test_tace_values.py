"""atomforge's single points against values from tace's own ASE calculator.

tests/tace_values.json is written by tests/tace_values.py, which runs
TACEAseCalc directly (cpu, float64) with the "tested" pins. The reference
contract only detects drift from the plugin's first recording; this test checks
that the plugin's absolute energies, forces and stress (units, sign, 3x3 layout)
are the library's.

    uv run pytest --atomforge-runtime -k tace_values
    uv run pytest --atomforge-runtime --atomforge-mps -k tace_values
"""

import json
from pathlib import Path

import numpy as np
import pytest

from atomforge_core.property import Property
from atomforge_core.resources.resource_models import ExecutionResources
from atomforge_core.structure import StructureData

from atomforge_tace.spec import TACE

pytestmark = pytest.mark.atomforge_runtime

VALUES = json.loads(Path(__file__).with_name("tace_values.json").read_text())
CHECKPOINTS = list(VALUES["values"])
STRUCTURES = list(VALUES["structures"])


def structure(name: str) -> StructureData:
    s = VALUES["structures"][name]
    return StructureData(
        positions=s["positions"], numbers=s["numbers"], cell=s["cell"], pbc=s["pbc"]
    )


def single_point(backend, checkpoint, name, resources):
    from atomforge_builtins.task.single_point import SinglePoint

    s = structure(name)
    properties = {Property.ENERGY, Property.FORCES}
    if all(s.pbc):
        properties.add(Property.STRESS)
    task = SinglePoint(structure=s, properties=frozenset(properties))
    return backend.execute(task, model=TACE(model=checkpoint), exec_resources=resources)


def check(result, expected, n_atoms, energy_tol, force_tol, stress_tol):
    assert result.energy / n_atoms == pytest.approx(
        expected["energy"] / n_atoms, abs=energy_tol
    )
    np.testing.assert_allclose(result.forces, expected["forces"], rtol=0, atol=force_tol)
    if "stress" in expected:
        np.testing.assert_allclose(
            np.asarray(result.stress).reshape(3, 3),
            expected["stress"],
            rtol=0,
            atol=stress_tol,
        )


@pytest.mark.parametrize("name", STRUCTURES)
@pytest.mark.parametrize("checkpoint", CHECKPOINTS)
def test_cpu_f64_matches_tace(atomforge_backend, checkpoint, name):
    # Same library, device and dtype as the script: agreement to round-off.
    resources = ExecutionResources(accelerator="cpu", precision="f64", strict=True)
    result = single_point(atomforge_backend, checkpoint, name, resources)
    expected = VALUES["values"][checkpoint][name]
    n_atoms = len(VALUES["structures"][name]["numbers"])
    check(result, expected, n_atoms, energy_tol=1e-10, force_tol=1e-9, stress_tol=1e-11)


@pytest.mark.parametrize("name", STRUCTURES)
def test_cpu_f32_close_to_tace_f64(atomforge_backend, name):
    # float32 against the float64 values: differences of float32 round-off.
    resources = ExecutionResources(accelerator="cpu", precision="f32", strict=True)
    result = single_point(atomforge_backend, "TACE-OAM-7M", name, resources)
    expected = VALUES["values"]["TACE-OAM-7M"][name]
    n_atoms = len(VALUES["structures"][name]["numbers"])
    check(result, expected, n_atoms, energy_tol=1e-5, force_tol=1e-4, stress_tol=1e-5)


@pytest.mark.atomforge_mps
@pytest.mark.parametrize("name", STRUCTURES)
def test_mps_f32_close_to_tace_f64(atomforge_backend, name):
    resources = ExecutionResources(accelerator="mps", precision="f32", strict=True)
    result = single_point(atomforge_backend, "TACE-OAM-7M", name, resources)
    expected = VALUES["values"]["TACE-OAM-7M"][name]
    n_atoms = len(VALUES["structures"][name]["numbers"])
    check(result, expected, n_atoms, energy_tol=1e-5, force_tol=1e-4, stress_tol=1e-5)


@pytest.mark.atomforge_cuda
@pytest.mark.parametrize("name", STRUCTURES)
def test_cuda_f64_matches_tace(atomforge_backend, name):
    resources = ExecutionResources(accelerator="cuda", precision="f64", strict=True)
    result = single_point(atomforge_backend, "TACE-OAM-7M", name, resources)
    expected = VALUES["values"]["TACE-OAM-7M"][name]
    n_atoms = len(VALUES["structures"][name]["numbers"])
    check(result, expected, n_atoms, energy_tol=1e-9, force_tol=1e-8, stress_tol=1e-10)


def test_stress_on_a_molecule_is_an_error(atomforge_backend):
    from atomforge_builtins.task.single_point import SinglePoint

    task = SinglePoint(
        structure=structure("ethanol"),
        properties=frozenset({Property.ENERGY, Property.STRESS}),
    )
    with pytest.raises(Exception, match="fully periodic"):
        atomforge_backend.execute(
            task,
            model=TACE(),
            exec_resources=ExecutionResources(accelerator="cpu", precision="f32"),
        )


@pytest.mark.parametrize("z", [84, 95])
def test_unsupported_element_is_a_clear_error(atomforge_backend, z):
    from atomforge_builtins.task.single_point import SinglePoint

    s = StructureData(
        positions=[[5.0, 5.0, 5.0], [5.0, 5.0, 6.8]],
        numbers=[z, 1],
        cell=[[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
        pbc=[False, False, False],
    )
    task = SinglePoint(structure=s, properties=frozenset({Property.ENERGY}))
    with pytest.raises(Exception, match="does not support atomic numbers"):
        atomforge_backend.execute(
            task,
            model=TACE(),
            exec_resources=ExecutionResources(accelerator="cpu", precision="f32"),
        )
