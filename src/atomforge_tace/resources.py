"""Translate atomforge's resource names into torch's, for tace.

The functions return plain strings, so they can be tested on the host without
torch.
"""

from atomforge_core.resources.resource_models import ResolvedResources

_DEVICES = {"cpu": "cpu", "cuda": "cuda", "mps": "mps"}
_DTYPES = {"f32": "float32", "f64": "float64"}


def torch_device(resolved: ResolvedResources) -> str:
    """Name of the torch device, for torch.device(...)."""
    if resolved.accelerator is None:
        return "cpu"
    try:
        return _DEVICES[resolved.accelerator]
    except KeyError:
        raise ValueError(
            f"Unsupported accelerator for tace: {resolved.accelerator!r}"
        ) from None


def torch_dtype(resolved: ResolvedResources) -> str:
    """Name of the torch dtype, for getattr(torch, ...).

    Without a requested precision the checkpoints' own dtype (float32) is used.
    """
    if resolved.precision is None:
        return "float32"
    try:
        return _DTYPES[resolved.precision]
    except KeyError:
        raise ValueError(
            f"Unsupported precision for tace: {resolved.precision!r}"
        ) from None


def matmul_precision(resolved: ResolvedResources, requested: str) -> str:
    """torch float32 matmul precision: "high" (TF32) only on cuda with f32."""
    if (
        requested == "high"
        and torch_device(resolved) == "cuda"
        and torch_dtype(resolved) == "float32"
    ):
        return "high"
    return "highest"
