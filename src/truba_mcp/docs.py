"""Search the TRUBA documentation (BM25 over sections).

Sources: the myquota tips (always; checked on TRUBA), a copy of
docs.truba.gov.tr kept in the user's cache folder (see webdocs), and whatever
TRUBA_DOCS names: files, folders (searched recursively) or glob patterns, separated by
the path separator (":" on macOS and Linux). Markdown, reStructuredText, Org
and plain-text files are read and split at their headings.
"""

from __future__ import annotations

import glob
import math
import os
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from datetime import date
from pathlib import Path

SUFFIXES = {".md", ".rst", ".org", ".txt"}
MAX_CHUNK = 1800
RST_UNDERLINE = re.compile(r"^([=\-~^*+#\"'`:.])\1{2,}\s*$")
WORD = re.compile(r"[a-z0-9_]+")
STOPWORDS = set("""
a an and are as at be by can do does for from how i if in is it my of on or so that the
this to was what when where which who why will with you your
ve bir bu da de icin ile ne nasil mi mu mı mü olan gibi daha cok en ya
""".split())


def normalize(text: str) -> str:
    text = text.replace("ı", "i").replace("İ", "i").lower()
    text = unicodedata.normalize("NFKD", text)
    return "".join(c for c in text if not unicodedata.combining(c))


def tokenize(text: str) -> list[str]:
    return [w for w in WORD.findall(normalize(text)) if len(w) > 1 and w not in STOPWORDS]


def _stem_words(source: str) -> str:
    return re.sub(r"[_\-.]+", " ", Path(source).stem) if "/" in source else ""


@dataclass
class Chunk:
    source: str
    heading: str
    text: str
    updated: str


def _split_long(heading: str, body: str) -> list[tuple[str, str]]:
    if len(body) <= MAX_CHUNK:
        return [(heading, body)]
    out, cur = [], ""
    for para in re.split(r"\n\s*\n", body):
        if cur and len(cur) + len(para) > MAX_CHUNK:
            out.append(cur)
            cur = ""
        cur = f"{cur}\n\n{para}" if cur else para
    if cur:
        out.append(cur)
    return [(heading if i == 0 else f"{heading} (continued)", c) for i, c in enumerate(out)]


def split_sections(text: str, suffix: str) -> list[tuple[str, str]]:
    lines = text.splitlines()
    sections: list[tuple[str, list[str]]] = [("", [])]
    i = 0
    while i < len(lines):
        line = lines[i]
        heading = None
        if suffix == ".md" and re.match(r"^#{1,6}\s", line):
            heading = line.lstrip("#").strip()
        elif suffix == ".org" and re.match(r"^\*+\s", line):
            heading = line.lstrip("*").strip()
        elif suffix == ".rst" and i + 1 < len(lines) and line.strip() \
                and RST_UNDERLINE.match(lines[i + 1]) and not RST_UNDERLINE.match(line):
            heading = line.strip()
            i += 1  # skip the underline
        if heading is not None:
            sections.append((heading, []))
        elif not (suffix == ".rst" and RST_UNDERLINE.match(line)):
            sections[-1][1].append(line)
        i += 1
    out = []
    for heading, body_lines in sections:
        body = "\n".join(body_lines).strip()
        if body or heading:
            out.extend(_split_long(heading, body))
    return out


def tips_chunks(myquota: Path) -> list[Chunk]:
    """The myquota tips: one chunk each."""
    try:
        text = myquota.read_text(encoding="utf-8")
    except OSError:
        return []
    m = re.search(r"cat <<'EOF'\n(.*?)\nEOF", text, re.S)
    if not m:
        return []
    updated = date.fromtimestamp(myquota.stat().st_mtime).isoformat()
    return [Chunk("myquota tips (checked on TRUBA)", f"Tip {n}", tip.strip(), updated)
            for n, tip in enumerate(re.split(r"\n\s*\n", m.group(1)), 1) if tip.strip()]


def doc_files(spec: str) -> list[Path]:
    files: list[Path] = []
    for entry in filter(None, (e.strip() for e in spec.split(os.pathsep))):
        entry = os.path.expanduser(entry)
        if any(c in entry for c in "*?["):
            matches = [Path(p) for p in glob.glob(entry, recursive=True)]
        elif os.path.isdir(entry):
            matches = [p for p in Path(entry).rglob("*")]
        else:
            matches = [Path(entry)]
        files += [p for p in sorted(matches) if p.is_file() and p.suffix.lower() in SUFFIXES]
    seen, unique = set(), []
    for p in files:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            unique.append(p)
    return unique


def web_chunks(folder: Path) -> list[Chunk]:
    """The cached pages of docs.truba.gov.tr (see webdocs), by section; the
    source is the page's address."""
    from . import webdocs
    when = webdocs.fetched_at(folder)
    updated = f"read from the site on {when:%Y-%m-%d}" if when else ""
    chunks: list[Chunk] = []
    for path in sorted(folder.glob("*.md")):
        url = webdocs.source_url(path) or str(path)
        text = path.read_text(encoding="utf-8", errors="replace").split("\n", 1)[-1]
        for heading, body in split_sections(text, ".md"):
            chunks.append(Chunk(url, heading or path.stem, body, updated))
    return chunks


class DocIndex:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        # The heading counts twice, and the file name once ("mac_openvpn.rst").
        self.tokens = [tokenize(f"{c.heading} {c.heading} {_stem_words(c.source)} {c.text}")
                       for c in chunks]
        self.tf = [Counter(t) for t in self.tokens]
        self.df: Counter[str] = Counter()
        for t in self.tokens:
            self.df.update(set(t))
        self.avgdl = sum(map(len, self.tokens)) / max(len(self.tokens), 1)
        self.vocab = sorted(self.df)

    @classmethod
    def build(cls, myquota: Path | None, spec: str,
              web_dir: Path | None = None) -> "DocIndex":
        chunks = tips_chunks(myquota) if myquota else []
        if web_dir is not None and web_dir.is_dir():
            chunks += web_chunks(web_dir)
        for path in doc_files(spec):
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            updated = date.fromtimestamp(path.stat().st_mtime).isoformat()
            for heading, body in split_sections(text, path.suffix.lower()):
                chunks.append(Chunk(str(path), heading or path.stem, body, updated))
        return cls(chunks)

    def _expand(self, term: str) -> list[str]:
        # Turkish adds suffixes ("kuyruk" -> "kuyruklarinda"): a query word of four
        # or more letters also matches longer words that start with it.
        if len(term) < 4:
            return [term] if term in self.df else []
        return [w for w in self.vocab if w.startswith(term)]

    def search(self, query: str, k: int = 5) -> list[tuple[float, Chunk]]:
        n = len(self.chunks)
        if not n:
            return []
        k1, b = 1.5, 0.75
        scores = [0.0] * n
        for term in set(tokenize(query)):
            for word in self._expand(term):
                idf = math.log(1 + (n - self.df[word] + 0.5) / (self.df[word] + 0.5))
                weight = 1.0 if word == term else 0.7
                for i, tf in enumerate(self.tf):
                    f = tf.get(word)
                    if f:
                        dl = len(self.tokens[i])
                        scores[i] += weight * idf * f * (k1 + 1) / (
                            f + k1 * (1 - b + b * dl / self.avgdl))
        ranked = sorted(((s, i) for i, s in enumerate(scores) if s > 0), reverse=True)
        return [(round(s, 2), self.chunks[i]) for s, i in ranked[:k]]
