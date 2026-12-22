import pytest

from truba_mcp import server


@pytest.fixture(autouse=True)
def no_web_docs_offline(request, monkeypatch):
    """Offline tests never read docs.truba.gov.tr; the live tests may."""
    if request.node.path.name != "test_live.py":
        monkeypatch.setenv("TRUBA_WEB_DOCS", "0")
        monkeypatch.setattr(server, "_index", None)
