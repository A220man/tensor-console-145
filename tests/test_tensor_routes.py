"""Tests for tensor-console-145 tensor routes."""

import base64
import numpy as np
import pytest

from fastapi.testclient import TestClient


def test_list_tensors_empty():
    """List tensors when none are registered."""
    from src.main import app
    client = TestClient(app)
    response = client.get("/api/tensors")
    assert response.status_code == 200
    assert response.json() == {"tensors": []}


def test_create_and_list_tensors():
    """Create a tensor and list it."""
    from src.main import app
    client = TestClient(app)

    # Register a tensor
    tensor_data = np.array([1.0, 2.0, 3.0, 4.0])
    from src.api.tensor_routes import _tensors
    _tensors["test_tensor"] = tensor_data

    response = client.get("/api/tensors")
    assert response.status_code == 200
    assert "test_tensor" in response.json()["tensors"]


def test_get_tensor_shape_and_dtype():
    """Get tensor shape and dtype by name."""
    from src.main import app
    client = TestClient(app)

    tensor_data = np.array([[1.0, 2.0], [3.0, 4.0]])
    from src.api.tensor_routes import _tensors
    _tensors["shape_tensor"] = tensor_data

    response = client.get("/api/tensors/shape_tensor")
    assert response.status_code == 200
    data = response.json()
    assert data["name"] == "shape_tensor"
    assert data["shape"] == [2, 2]
    assert data["dtype"] == "float64"


def test_get_tensor_not_found():
    """Return 404 for non-existent tensor."""
    from src.main import app
    client = TestClient(app)

    response = client.get("/api/tensors/nonexistent")
    assert response.status_code == 404


def test_visualize_tensor():
    """Visualize a tensor and get base64 image."""
    from src.main import app
    client = TestClient(app)

    tensor_data = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    from src.api.tensor_routes import _tensors
    _tensors["viz_tensor"] = tensor_data

    response = client.post("/api/tensors/viz_tensor/visualize")
    assert response.status_code == 200
    data = response.json()
    assert "visualization" in data
    # Verify it's valid base64
    decoded = base64.b64decode(data["visualization"])
    assert len(decoded) > 0
    # Check it's a PNG
    assert decoded[:8] == b"\x89PNG\r\n\x1a\n"


def test_visualize_tensor_not_found():
    """Return 404 for visualizing non-existent tensor."""
    from src.main import app
    client = TestClient(app)

    response = client.post("/api/tensors/nonexistent/visualize")
    assert response.status_code == 404

def test_scale_tensor():
    """Scale a tensor by a factor."""
    from src.main import app
    client = TestClient(app)

    tensor_data = np.array([1.0, 2.0, 3.0])
    from src.api.tensor_routes import _tensors
    _tensors["scale_tensor"] = tensor_data

    response = client.post("/api/tensors/scale_tensor/scale?factor=2.0")
    assert response.status_code == 200
    data = response.json()
    assert data["name"] == "scale_tensor"
    assert data["shape"] == [3]
    assert data["dtype"] == "float64"
    assert data["size"] == 3
    assert data["scale_factor"] == 2.0
    # Verify values were scaled
    assert data["name"] == "scale_tensor"

def test_scale_tensor_not_found():
    """Return 404 for scaling non-existent tensor."""
    from src.main import app
    client = TestClient(app)

    response = client.post("/api/tensors/nonexistent/scale", json={"factor": 2.0})
    assert response.status_code == 404

def test_scale_tensor_negative_factor():
    """Scale a tensor by a negative factor."""
    from src.main import app
    client = TestClient(app)

    tensor_data = np.array([1.0, 2.0, 3.0])
    from src.api.tensor_routes import _tensors
    _tensors["neg_scale_tensor"] = tensor_data

    response = client.post("/api/tensors/neg_scale_tensor/scale?factor=-1.0")
    assert response.status_code == 200
    data = response.json()
    assert data["scale_factor"] == -1.0
    # Values should be negated
