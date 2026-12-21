from pathlib import Path

from truba_mcp.docs import DocIndex, normalize, split_sections

MYQUOTA = Path(__file__).resolve().parents[1] / "bin" / "myquota"


def test_turkish_normalization():
    assert normalize("Kuyruklarında İŞLER çalışıyor") == "kuyruklarinda isler calisiyor"


def test_rst_and_md_sections():
    rst = "Title\n=====\n\nintro\n\nSub\n---\n\nbody text\n"
    assert [h for h, _ in split_sections(rst, ".rst")] == ["Title", "Sub"]
    md = "# A\none\n## B\ntwo\n"
    assert split_sections(md, ".md") == [("A", "one"), ("B", "two")]


def test_tips_are_indexed_and_found():
    idx = DocIndex.build(MYQUOTA, "")
    assert len(idx.chunks) >= 25
    hits = idx.search("AssocGrpCpuLimit waiting job")
    assert hits and "AssocGrpCpuLimit" in hits[0][1].text


def test_prefix_match_for_turkish_suffixes(tmp_path):
    (tmp_path / "a.rst").write_text("Kuyruklar\n=========\n\nhamsi kuyruklarında 56 çekirdek\n")
    (tmp_path / "b.md").write_text("# Other\nnothing relevant here\n")
    idx = DocIndex.build(None, str(tmp_path))
    hits = idx.search("kuyruk")
    assert hits and hits[0][1].source.endswith("a.rst")
