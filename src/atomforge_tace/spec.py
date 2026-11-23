from typing import Annotated, Literal

from pydantic import Field

from atomforge_core.model.spec import ModelSpec, Setting, Variant

from atomforge_tace.definitions import model_kind

# Foundation-model checkpoints that tace 0.2.4 can load. Names are the keys of
# tace.foundations.tace_foundations. Left out: TACE-OMat24-RRA-1.0 and
# TACE-OAM-RRA-Preview, which the TACE docs mark as requiring tace==0.2.0
# (https://tace.readthedocs.io/en/latest/guide/foundation.html), and the
# legacy TACE-v1-* checkpoints (tace==0.1.0).
TACECheckpoint = Literal[
    "TACE-OAM-7M",
    "TACE-OMat24-7M",
    "TACE-OAM-L",
    "TACE-OMat24-L",
    "TECE-OAM-RRA-1.0",
    "TECE-OMat24-RRA-1.0",
]


class TACE(ModelSpec):
    """A TACE/TECE foundation model.

    The checkpoint is downloaded from Hugging Face (xvzemin/tace-foundations)
    on first use and cached in ~/.cache/tace by the tace package.
    """

    # The profiles offered by the environment factory. "tested" must be the default.
    environment_profile: Literal["tested", "latest"] = "tested"
    kind: Literal["tace"] = model_kind

    model: Annotated[TACECheckpoint, Variant] = Field(
        default="TACE-OAM-7M",
        description=(
            "Foundation-model checkpoint. OMat24 models are trained on OMat24; "
            "OAM models are further trained on sAlex and MPtrj (PBE/PBE+U). "
            "7M < L < TECE-*-RRA-1.0 in size and accuracy."
        ),
    )
    # float32 matrix multiplication precision. "high" allows TF32 and is applied
    # only on cuda with f32; everywhere else the plugin runs at "highest".
    matmul_precision: Annotated[Literal["highest", "high"], Setting] = "highest"
