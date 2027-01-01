"""Tensor inspection routes for tensor-console-145."""

from fastapi import APIRouter, HTTPException, Query
import numpy as np

router = APIRouter(prefix="/api/tensors", tags=["tensors"])

# In-memory tensor registry
_tensors: dict[str, np.ndarray] = {}


@router.get("")
async def list_tensors():
    """List all registered tensor names."""
    return {"tensors": list(_tensors.keys())}


@router.get("/{name}")
async def get_tensor(name: str):
    """Get tensor shape and dtype by name."""
    if name not in _tensors:
        raise HTTPException(status_code=404, detail=f"Tensor '{name}' not found")
    tensor = _tensors[name]
    return {
        "name": name,
        "shape": tensor.shape,
        "dtype": str(tensor.dtype),
        "size": tensor.size,
    }


@router.post("/{name}/visualize")
async def visualize_tensor(name: str):
    """Generate a visualization of the tensor and return base64-encoded image."""
    import base64
    from io import BytesIO

    if name not in _tensors:
        raise HTTPException(status_code=404, detail=f"Tensor '{name}' not found")

    tensor = _tensors[name]

    import matplotlib
    matplotlib.use("Agg")  # Non-interactive backend
    import matplotlib.pyplot as plt

    ndarray = np.asarray(tensor)

    fig, ax = plt.subplots()
    if ndarray.ndim == 1:
        ax.plot(ndarray)
        ax.set_title(f"1D Tensor: {ndarray.shape}")
    elif ndarray.ndim == 2:
        im = ax.imshow(ndarray, aspect="auto")
        fig.colorbar(im, ax=ax)
        ax.set_title(f"2D Tensor: {ndarray.shape}")
    else:
        ax.text(
            0.5, 0.5, f"Tensor shape: {ndarray.shape}", ha="center", va="center"
        )
        ax.set_title(f"High-D Tensor: {ndarray.shape}")

    buf = BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    image_base64 = base64.b64encode(buf.read()).decode("utf-8")

    return {"name": name, "visualization": image_base64, "format": "png"}

@router.post("/{name}/scale")
async def scale_tensor(name: str, factor: float = Query(default=1.0)):
    """Scale a tensor by a scalar factor."""
    if name not in _tensors:
        raise HTTPException(status_code=404, detail=f"Tensor '{name}' not found")
    tensor = _tensors[name]
    _tensors[name] = tensor * factor
    return {
        "name": name,
        "shape": list(_tensors[name].shape),
        "dtype": str(_tensors[name].dtype),
        "size": _tensors[name].size,
        "scale_factor": factor,
    }
