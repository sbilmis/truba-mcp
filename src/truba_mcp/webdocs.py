"""A copy of the public TRUBA documentation (docs.truba.gov.tr) for search_docs.

The site is read as a browser reads it: the pages linked from its home page,
with plain GET requests and no other data. The article text of each page is
kept as Markdown in the user's cache folder and refreshed when it is more than
a week old. When the site cannot be reached, the copy already there is used.
"""

from __future__ import annotations

import html
import os
import re
import shutil
import ssl
import sys
import tempfile
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from importlib import resources
from urllib.parse import urljoin, urlparse

import certifi

BASE = "https://docs.truba.gov.tr/"
MAX_AGE = timedelta(days=7)
USER_AGENT = "truba-mcp (documentation cache)"
STAMP = ".fetched"
MAX_PAGES = 400


def cache_dir() -> Path:
    """TRUBA_DOCS_CACHE, else the platform's cache folder."""
    if os.environ.get("TRUBA_DOCS_CACHE"):
        return Path(os.environ["TRUBA_DOCS_CACHE"]).expanduser()
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    elif os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "truba-mcp" / "docs.truba.gov.tr"


def fetched_at(folder: Path) -> datetime | None:
    try:
        return datetime.fromisoformat((folder / STAMP).read_text().strip())
    except (OSError, ValueError):
        return None


def is_fresh(folder: Path, now: datetime | None = None) -> bool:
    when = fetched_at(folder)
    return when is not None and (now or datetime.now()) - when < MAX_AGE


# docs.truba.gov.tr sends its own certificate without the intermediate one
# (checked 2026-12-22): browsers fetch that themselves, Python does not. The
# intermediate (TUBITAK Kamu SM SSL, version 2, valid to 2027-04) is shipped;
# if the site changes it, the one its certificate names is fetched instead.
# Either way trust still ends at the usual root certificates (certifi).
_ctx: ssl.SSLContext | None = None


def _context() -> ssl.SSLContext:
    global _ctx
    if _ctx is None:
        _ctx = ssl.create_default_context(cafile=certifi.where())
        for f in (resources.files("truba_mcp") / "data").iterdir():
            if f.name.endswith(".pem"):
                _ctx.load_verify_locations(cadata=f.read_text())
    return _ctx


def _add_missing_intermediate(url: str, timeout: float) -> bool:
    """Fetch the intermediate certificate the site's certificate names (its
    "CA Issuers" address), as browsers do. True when one was added."""
    host = urlparse(url).hostname or ""
    try:
        leaf = ssl.get_server_certificate((host, 443), timeout=timeout)
        with tempfile.NamedTemporaryFile("w", suffix=".pem", delete=False) as f:
            f.write(leaf)
        try:
            issuers = ssl._ssl._test_decode_cert(f.name).get("caIssuers", ())  # type: ignore[attr-defined]
        finally:
            os.unlink(f.name)
        for aia in issuers:
            with urllib.request.urlopen(aia, timeout=timeout) as r:
                der = r.read()
            _context().load_verify_locations(cadata=ssl.DER_cert_to_PEM_cert(der))
            return True
    except (OSError, ValueError, AttributeError, ssl.SSLError):
        pass
    return False


def _get(url: str, timeout: float) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        r = urllib.request.urlopen(req, timeout=timeout, context=_context())
    except urllib.error.URLError as e:
        if not isinstance(e.reason, ssl.SSLCertVerificationError):
            raise
        if not _add_missing_intermediate(url, timeout):
            raise
        r = urllib.request.urlopen(req, timeout=timeout, context=_context())
    with r:
        return r.read().decode("utf-8", errors="replace")


def page_links(home_html: str, base: str | None = None) -> list[str]:
    """The site's pages linked from its home page (its whole table of contents)."""
    base = base or BASE
    host = urlparse(base).netloc
    skip = {urljoin(base, p) for p in ("index.html", "genindex.html", "search.html")}
    seen: list[str] = []
    for href in re.findall(r'href="([^"#?]+\.html)(?:#[^"]*)?"', home_html):
        url = urljoin(base, href)
        if urlparse(url).netloc == host and url not in skip and url not in seen:
            seen.append(url)
    return seen[:MAX_PAGES]


def to_markdown(page_html: str) -> tuple[str, str]:
    """(title, Markdown) of a Sphinx page's article."""
    m = re.search(r"<article[^>]*>(.*?)</article>", page_html, re.S)
    body = m.group(1) if m else ""
    body = re.sub(r"<(script|style)[^>]*>.*?</\1>", "", body, flags=re.S)
    body = re.sub(r'<a class="headerlink"[^>]*>.*?</a>', "", body, flags=re.S)

    def pre(mm: re.Match) -> str:
        code = html.unescape(re.sub(r"<[^>]+>", "", mm.group(1)))
        return "\n```\n" + code.strip("\n") + "\n```\n"

    body = re.sub(r"<pre[^>]*>(.*?)</pre>", pre, body, flags=re.S)
    for n in range(1, 5):
        body = re.sub(rf"<h{n}[^>]*>(.*?)</h{n}>",
                      lambda mm, n=n: "\n" + "#" * n + " " + mm.group(1) + "\n", body, flags=re.S)
    body = re.sub(r"<li[^>]*>", "\n- ", body)
    body = re.sub(r"<(br|/p|/tr|/dt|/dd|/div|/table)[^>]*>", "\n", body)
    body = re.sub(r"</t[dh]>", " | ", body)
    text = html.unescape(re.sub(r"<[^>]+>", "", body))
    lines, in_code = [], False
    for line in text.splitlines():
        if line.startswith("```"):
            in_code = not in_code
        lines.append(line.rstrip() if in_code else re.sub(r"[ \t]+", " ", line).strip())
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    t = re.search(r"<title>(.*?)</title>", page_html, re.S)
    title = html.unescape(t.group(1)).split(" — ")[0].strip() if t else ""
    return title, text


def file_name(url: str) -> str:
    path = urlparse(url).path.strip("/") or "index.html"
    return path.removesuffix(".html").replace("/", "__") + ".md"


def fetch(folder: Path, base: str | None = None, timeout: float = 20,
          workers: int = 4) -> int:
    """Download the site into folder (replacing it); returns the page count."""
    base = base or BASE
    links = page_links(_get(base, timeout), base)
    if not links:
        raise RuntimeError(f"no pages found on {base}")

    def one(url: str) -> tuple[str, str, str] | None:
        try:
            title, text = to_markdown(_get(url, timeout))
        except OSError:
            return None
        return (url, title, text) if text else None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        pages = [p for p in pool.map(one, links) if p]
    if len(pages) < len(links) // 2:
        raise RuntimeError(f"only {len(pages)} of {len(links)} pages could be read")
    folder.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".tmp-", dir=folder.parent))
    now = datetime.now().replace(microsecond=0)
    for url, title, text in pages:
        head = "" if text.startswith("# ") else f"# {title}\n\n"
        (tmp / file_name(url)).write_text(f"<!-- {url} -->\n{head}{text}\n", encoding="utf-8")
    (tmp / STAMP).write_text(now.isoformat())
    if folder.exists():
        shutil.rmtree(folder)
    tmp.rename(folder)
    return len(pages)


def ensure(folder: Path | None = None) -> str:
    """Refresh the copy when it is missing or old; a short status line."""
    folder = folder or cache_dir()
    if is_fresh(folder):
        return f"copy of {BASE} from {fetched_at(folder):%Y-%m-%d}"
    try:
        n = fetch(folder)
        return f"copy of {BASE} refreshed now ({n} pages)"
    except (OSError, RuntimeError) as e:
        when = fetched_at(folder)
        if when:
            return f"copy of {BASE} from {when:%Y-%m-%d} (could not refresh: {e})"
        return f"{BASE} could not be read ({e}); searching local documents only"


def source_url(md_file: Path) -> str | None:
    """The page URL recorded on the first line of a cached page."""
    try:
        with md_file.open(encoding="utf-8") as f:
            m = re.match(r"<!-- (\S+) -->", f.readline())
    except OSError:
        return None
    return m.group(1) if m else None
