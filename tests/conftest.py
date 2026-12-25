import pytest

from truba_mcp import login, server


@pytest.fixture(autouse=True)
def no_web_docs_offline(request, monkeypatch):
    """Offline tests never read docs.truba.gov.tr or reach ARF-ACC; the live
    tests may."""
    if request.node.path.name != "test_live.py":
        monkeypatch.setenv("TRUBA_WEB_DOCS", "0")
        monkeypatch.setattr(server, "_index", None)
        # Nor ARF-ACC, whatever TRUBA_ACC_HOST says; tests that want it stub it.
        monkeypatch.setattr(server, "acc_remote", None)
        # Nor this computer's login files: an empty profile.d, unless a test
        # writes one.
        empty = request.getfixturevalue("tmp_path_factory").mktemp("login")
        monkeypatch.setattr(login, "PROFILE_D", str(empty / "profile.d"))
        monkeypatch.setattr(login, "MOTD", str(empty / "motd"))
