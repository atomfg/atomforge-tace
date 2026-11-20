from atomforge_core.model.metadata import ModelMetadata, Reference
from atomforge_core.property import Property
from atomforge_core.resources.resource_caps import ResourceCapabilities

# Unique across every installed plugin. Users select the model by this string.
model_kind = "tace"

# All TACE foundation checkpoints are trained with target_property
# ["energy", "forces", "stress"]; forces and stress are autograd derivatives
# of the energy (tace/models/adapter.py). See "Model notes" in the README.
TACESupportedProperties = frozenset(
    {Property.ENERGY, Property.FORCES, Property.STRESS}
)

# tace is plain PyTorch (e3nn, torch_geometric). Tested on cpu (f32, f64) and
# mps (f32; torch has no float64 on MPS). cuda is the library's primary target
# (docs/guide/foundation.rst) but has not been run by this plugin's author on
# an NVIDIA GPU; it is declared because nothing in the default code path is
# cpu- or mps-specific and the library itself defaults to cuda. "rocm" is left
# out until the model has run on an AMD GPU.
TACEResourceCapabilities = ResourceCapabilities(
    accelerator=["cpu", "cuda", "mps"],
    precision={"cpu": ["f32", "f64"], "cuda": ["f32", "f64"], "mps": ["f32"]},
)

TACEMetadata = ModelMetadata(
    id=model_kind,
    name="TACE / TECE foundation models",
    method_family="mlip",
    description=(
        "Tensor Atomic Cluster Expansion (TACE) and Edge Cluster Expansion "
        "(TECE) universal interatomic potentials trained on OMat24 "
        "(and sAlex + MPtrj for the OAM checkpoints)."
    ),
    references=(
        Reference(label="tace", url="https://github.com/xvzemin/tace", kind="repo"),
        Reference(
            label="TACE documentation",
            url="https://tace.readthedocs.io/en/latest/",
            kind="docs",
        ),
        Reference(
            label="Xu, Xie, Hu: Spectral/Spatial Tensor Atomic Cluster Expansion",
            url="https://arxiv.org/abs/2509.14961",
            kind="paper",
        ),
        Reference(
            label="Xu, Xie, Hu: Edge Cluster Expansion with Radial Rotary Attention",
            url="https://arxiv.org/abs/2607.10664",
            kind="paper",
        ),
        Reference(
            label="Weights (CC BY 4.0)",
            url="https://huggingface.co/xvzemin/tace-foundations",
            kind="homepage",
        ),
    ),
)
