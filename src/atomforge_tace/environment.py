from atomforge_core.env.env import EnvironmentSpec
from atomforge_core.env.factory import DependencySummary, EnvironmentFactory

from atomforge_tace.spec import TACE

# The worker environment. tace pulls in torch, torch_geometric, e3nn, ase,
# matscipy (the default neighbour list), lightning, hydra and others. "tested"
# pins tace and the packages that determine its numbers; "latest" lets users
# opt into newer versions. numpy 2.5.4 is the newest numpy on the CPU-only
# torch index that CI resolves against.
TESTED_REQUIREMENTS = (
    "tace==0.2.4",
    "torch==2.15.0",
    "numpy==2.5.4",
    "e3nn==0.6.0",
    "torch-geometric==2.8.1",
    "matscipy==1.3.1",
    "ase==3.29.0",
)
LATEST_REQUIREMENTS = (
    "tace>=0.2.4",
    "torch>=2.15.0",
    "numpy>=2.5.4",
)

# The environment name becomes the name of the uv project that atomforge
# resolves, so it must differ from every requirement: "tace" would make the
# project depend on itself.
ENVIRONMENT_PROFILES = {
    "tested": EnvironmentSpec(
        name="atomforge-tace-worker", python="==3.12.*", requirements=TESTED_REQUIREMENTS
    ),
    # <3.15: tace requires matscipy and lmdb, which have no CPython 3.15
    # wheels yet (matscipy 1.3.1, lmdb 3.0.0: cp314 at most; their sdists need
    # a C compiler). Lift the cap when both publish cp315 wheels.
    "latest": EnvironmentSpec(
        name="atomforge-tace-worker",
        python=">=3.12,<3.15",
        requirements=LATEST_REQUIREMENTS,
    ),
}


class TACEEnvironmentFactory(EnvironmentFactory[TACE]):
    # Every requirement and Python version that build() can return.
    dependency_summary = DependencySummary(
        possible_requirements=TESTED_REQUIREMENTS + LATEST_REQUIREMENTS,
        possible_python=("==3.12.*", ">=3.12,<3.15"),
    )

    def build(self, spec: TACE) -> EnvironmentSpec:
        # Deterministic in the spec; does not inspect the machine. The
        # checkpoint does not change the requirements.
        return ENVIRONMENT_PROFILES[spec.environment_profile]
