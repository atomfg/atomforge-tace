"""The atomforge-testing contracts for the TACE plugin.

    uv run pytest                            # wiring
    uv run pytest --atomforge-environment    # + the model environment resolves
    uv run pytest --atomforge-runtime        # + runs the model
    uv run pytest --atomforge-runtime --atomforge-mps

The runtime run also compares the model's results with the references in
tests/test_contracts/; a missing one is recorded on the first run.
"""

from pathlib import Path

from atomforge_core.resources.resource_models import ExecutionResources
from atomforge_testing import ModelManifestCase, ModelPluginContract, ModelPhysics

from atomforge_tace.manifest import tace_manifest

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def tace_spec_factory(model_cls):
    # The smallest checkpoint (28 MB). Every checkpoint the spec offers has the
    # same outputs and the same symmetry properties (see README, Model notes);
    # tests/test_tace_values.py checks each checkpoint against tace directly.
    return model_cls(model="TACE-OAM-7M")


class TestTACE(ModelPluginContract):
    manifest_case = ModelManifestCase(
        manifest=tace_manifest,
        entry_point_name="tace",
        entry_point_package="atomforge-tace",
        pyproject_path=PYPROJECT,
        expected_entry_point_target="atomforge_tace.manifest:tace_manifest",
        model_spec_factory=tace_spec_factory,
        runtime_exec_resources=ExecutionResources(accelerator="cpu", precision="f32"),
        # Forces and stress are autograd derivatives of the energy
        # (tace/models/adapter.py: -dE/dpositions, -dE/dstrain), and the
        # architecture is O(3)-equivariant by construction (Clebsch-Gordan /
        # irreducible Cartesian tensor products; arXiv:2509.14961). These are
        # the defaults, stated here so that a reader sees the claim.
        physics=ModelPhysics(
            conservative_forces=True,
            translation_invariant=True,
            rotation_invariant=True,
        ),
        # physics_structures: the defaults (ethanol, Cu(111) slab, Si bulk).
        # TACE handles periodic and non-periodic systems.
    )
