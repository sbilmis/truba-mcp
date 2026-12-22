from datetime import datetime, timedelta

import pytest

from truba_mcp import webdocs
from truba_mcp.docs import DocIndex

HOME = """<html><nav>
<a href="0-truba/truba_iletisim.html">Destek</a>
<a href="1-kaynaklar/arf/arf_kuyruk_bilgisi.html#top">Kuyruk</a>
<a href="genindex.html">Index</a><a href="https://elsewhere.example/x.html">x</a>
<a href="0-truba/truba_iletisim.html">again</a></nav></html>"""

PAGE = """<html><head><title>Kuyruk Bilgisi — TRUBA Kullanıcı Dokümanları</title></head>
<body><nav>menu menu</nav><article class="bd-article">
<h1>Kuyruk Bilgisi<a class="headerlink" href="#k">#</a></h1>
<p>hamsi kuyruğunda <strong>56</strong> çekirdek.</p>
<h2>Örnek</h2><div class="highlight"><pre><span>#SBATCH -p hamsi</span>
<span>#SBATCH -N 1</span></pre></div>
<ul><li>bir</li><li>iki</li></ul></article></body></html>"""


def test_page_links_are_the_sites_own_pages():
    assert webdocs.page_links(HOME, "https://docs.example/") == [
        "https://docs.example/0-truba/truba_iletisim.html",
        "https://docs.example/1-kaynaklar/arf/arf_kuyruk_bilgisi.html"]


def test_article_to_markdown():
    title, text = webdocs.to_markdown(PAGE)
    assert title == "Kuyruk Bilgisi"
    assert text.startswith("# Kuyruk Bilgisi\n") and "#\n" not in text and "menu" not in text
    assert "hamsi kuyruğunda 56 çekirdek." in text
    assert "```\n#SBATCH -p hamsi\n#SBATCH -N 1\n```" in text
    assert "- bir\n" in text and "## Örnek" in text


def fake_site(monkeypatch, fail=False):
    def get(url, timeout):
        if fail:
            raise OSError("no route to host")
        return HOME if url == "https://docs.example/" else PAGE
    monkeypatch.setattr(webdocs, "_get", get)
    monkeypatch.setattr(webdocs, "BASE", "https://docs.example/")


def test_fetch_and_search_by_page_address(tmp_path, monkeypatch):
    fake_site(monkeypatch)
    folder = tmp_path / "docs"
    assert webdocs.ensure(folder).endswith("refreshed now (2 pages)")
    assert webdocs.is_fresh(folder)
    idx = DocIndex.build(None, "", folder)
    hit = idx.search("hamsi kuyruk çekirdek")[0][1]
    assert hit.source.startswith("https://docs.example/") and "read from the site" in hit.updated
    assert "<!--" not in hit.text


def test_old_copy_is_refreshed_and_kept_when_the_site_is_down(tmp_path, monkeypatch):
    fake_site(monkeypatch)
    folder = tmp_path / "docs"
    webdocs.ensure(folder)
    old = datetime.now() - timedelta(days=8)
    (folder / webdocs.STAMP).write_text(old.isoformat())
    assert not webdocs.is_fresh(folder)
    fake_site(monkeypatch, fail=True)
    status = webdocs.ensure(folder)
    assert "could not refresh" in status and len(list(folder.glob("*.md"))) == 2
    assert "searching local documents only" in webdocs.ensure(tmp_path / "never")


def test_cache_folder_follows_the_setting(monkeypatch, tmp_path):
    monkeypatch.setenv("TRUBA_DOCS_CACHE", str(tmp_path / "c"))
    assert webdocs.cache_dir() == tmp_path / "c"


def test_shipped_intermediate_certificate_loads():
    ctx = webdocs._context()
    names = [dict(x[0] for x in c["subject"]).get("commonName", "") for c in ctx.get_ca_certs()]
    assert any("Kamu SM SSL Sertifika Hizmet" in n for n in names)
