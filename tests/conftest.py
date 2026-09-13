import pytest

from mujoco_mcp import server
from mujoco_mcp.sessions import SessionRegistry
from mujoco_mcp.viewer import ViewerController


@pytest.fixture(autouse=True)
def fresh_registry(monkeypatch):
    monkeypatch.setattr(server, "REGISTRY", SessionRegistry())
    viewer = ViewerController(server._advance)
    monkeypatch.setattr(server, "VIEWER", viewer)
    monkeypatch.delenv("MUJOCO_MCP_MODEL_ROOTS", raising=False)
    yield
    viewer.close()
