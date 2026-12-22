import subprocess
import sys
from pathlib import Path

from truba_mcp import context, rules, server

ROOT = Path(__file__).resolve().parents[1]


def test_shipped_file_is_up_to_date():
    """context/TRUBA-AGENTS.md is what `truba-mcp agents-md` prints; regenerate
    it with: uv run truba-mcp agents-md > context/TRUBA-AGENTS.md"""
    assert (ROOT / "context" / "TRUBA-AGENTS.md").read_text() == context.markdown()


def test_every_section_can_be_read_alone():
    for name in context.SECTIONS:
        text = context.section(name)
        assert text.strip() and "<!--" not in text, name


def test_it_says_what_it_is():
    text = context.markdown()
    assert "unofficial" in text.lower() and rules.CHECKED in text
    assert "trubadestek@tubitak.gov.tr" in text and "grid-teknik" not in text


def test_numbers_come_from_the_rules():
    text = context.section("partitions")
    for part in rules.MAX_MEM_PER_CPU_MB:
        assert f"| {part} |" in text, part
        assert f"{rules.MAX_MEM_PER_CPU_MB[part]:,} MB" in text, part
    assert "(10 per GPU)" in text and "(20 per GPU)" in text
    assert "akya-cuda 10, barbun-cuda 20" in context.section("gpu")


def test_tools_it_names_exist():
    import asyncio
    from mcp import Client

    async def go():
        async with Client(server.mcp) as c:
            return {t.name for t in (await c.list_tools()).tools}
    have = asyncio.run(go()) | set(context.OPT_IN_TOOLS)
    named = set(context.TOOL_NAMES)
    assert named <= have, named - have
    assert have <= named, have - named


def test_cli_prints_it():
    out = subprocess.run([sys.executable, "-m", "truba_mcp", "agents-md"],
                         capture_output=True, text=True, check=True).stdout
    assert out == context.markdown()
    r = subprocess.run([sys.executable, "-m", "truba_mcp", "nonsense"],
                       capture_output=True, text=True)
    assert r.returncode == 2 and "agents-md" in r.stderr + r.stdout
