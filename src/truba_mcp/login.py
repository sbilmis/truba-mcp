"""What TRUBA shows a user at login: announcement boxes and printed text.

TRUBA's login scripts (/etc/profile.d/arf.sh, which sources the scripts in
/arf/scripts/login) show announcements in a whiptail pop-up box, print warnings
about the user's own account (portal registration missing, jobs run on the
login node, low job efficiency) and a usage summary. Some SSH apps and editors
never show the box, and a non-interactive login (the one these tools use)
sends the printed text to /dev/null.

SCRIPT runs the same profile.d scripts as the user, in a subshell with
whiptail and dialog replaced by a function that prints the box as text, and
records where a script ended the session (some call exit for suspended or
closed accounts). It is run from a non-login shell, so it works even when the
login itself is ended by those scripts. Checked on ARF and ARF-ACC on
2026-12-25.
"""

from __future__ import annotations

import re
import textwrap
from typing import Any

PROFILE_D = "/etc/profile.d"
MOTD = "/etc/motd /etc/motd.d/* /run/motd.d/*"
MAX_TEXT = 6000


def script(profile_d: str | None = None, motd: str | None = None) -> str:
    """The remote script; $1 is a random token that marks its own lines."""
    profile_d, motd = profile_d or PROFILE_D, motd or MOTD
    return rf"""__tm_tok=$1
__tm_box() {{
    __tm_t= __tm_m=
    while [ $# -gt 0 ]; do
        case $1 in
            --title|--backtitle|--msgbox|--infobox|--yesno|--inputbox|--textbox)
                if [ $# -lt 2 ]; then shift; continue; fi
                case $1 in
                    --title) __tm_t=$2 ;;
                    --textbox) __tm_m=$(head -c 20000 -- "$2" 2>/dev/null) ;;
                    --backtitle) ;;
                    *) __tm_m=$2 ;;
                esac
                shift 2 ;;
            *) shift ;;
        esac
    done
    printf '\n%s BOX %s\n' "$__tm_tok" "$__tm_t"
    printf '%b\n' "$__tm_m"
    printf '%s END\n' "$__tm_tok"
}}
whiptail() {{ __tm_box "$@"; }}
dialog() {{ __tm_box "$@"; }}
clear() {{ :; }}
tput() {{ :; }}
printf '%s MOTD\n' "$__tm_tok"
cat {motd} 2>/dev/null | head -c 20000
printf '\n%s LOGIN\n' "$__tm_tok"
(
    for __tm_f in {profile_d}/*.sh; do
        [ -r "$__tm_f" ] || continue
        printf '\n%s FILE %s\n' "$__tm_tok" "$__tm_f"
        . "$__tm_f"
    done
    printf '\n%s DONE\n' "$__tm_tok"
) 2>&1 | head -c 200000
"""


ANSI = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[()][0-9A-Za-z]|[=>78])")
# What `date` prints, as TRUBA's scripts echo it: Fri Dec 25 16:10:00 +03 2026
DATE_LINE = re.compile(r"^[A-Z][a-z]{2} [A-Z][a-z]{2} +\d{1,2} \d\d:\d\d:\d\d"
                       r"(?: [A-Z]{2,5}| [+-]\d{2,4})? \d{4}$")
NO_TERMINAL = "TERM environment variable needs set"
FRAME = re.compile(r"^\s*#{5,}\s*$")


def clean(text: str) -> str:
    """The text as a person would read it: no colour codes, date stamps,
    frames of #, terminal errors or runs of blank lines."""
    text = ANSI.sub("", text).replace("\r", "")
    lines = []
    for line in text.split("\n"):
        line = line.rstrip()
        if DATE_LINE.match(line.strip()) or NO_TERMINAL in line or FRAME.match(line):
            continue
        if not line and (not lines or not lines[-1]):
            continue
        lines.append(line)
    out = textwrap.dedent("\n".join(lines)).strip()
    if len(out) > MAX_TEXT:
        out = out[:MAX_TEXT].rstrip() + "\n[cut]"
    return out


def parse(out: str, tok: str) -> dict[str, Any]:
    """What SCRIPT printed: boxes (title, text), the printed text, the motd,
    and the file whose exit ended the session ("" if none did)."""
    boxes: list[dict[str, str]] = []
    printed: list[str] = []
    motd: list[str] = []
    part, box, last_file, done, no_term = "", None, "", False, False
    for line in out.split("\n"):
        if line.startswith(tok + " "):
            word, _, rest = line[len(tok) + 1:].partition(" ")
            if word in ("MOTD", "LOGIN"):
                part = word
            elif word == "BOX":
                box = {"title": rest.strip(), "lines": []}
            elif word == "END" and box is not None:
                boxes.append({"title": clean(box["title"]),
                              "text": clean("\n".join(box["lines"]))})
                box = None
            elif word == "FILE":
                last_file = rest.strip()
            elif word == "DONE":
                done = True
            continue
        if box is not None:
            box["lines"].append(line)
        elif part == "MOTD":
            motd.append(line)
        elif part == "LOGIN":
            no_term = no_term or NO_TERMINAL in line
            printed.append(line)
    return {"boxes": [b for b in boxes if b["title"] or b["text"]],
            "printed": clean("\n".join(printed)), "motd": clean("\n".join(motd)),
            "ended_in": "" if done or not part else last_file,
            "box_not_read": no_term}


def merge(per_cluster: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """One answer for several clusters: a box shown on both is listed once."""
    boxes: list[dict[str, Any]] = []
    for c, r in per_cluster.items():
        for b in r["boxes"]:
            same = next((x for x in boxes
                         if x["title"] == b["title"] and x["text"] == b["text"]), None)
            if same:
                same["clusters"].append(c)
            else:
                boxes.append({**b, "clusters": [c]})
    out: dict[str, Any] = {
        "announcements": boxes,
        "login_text": {c: r["printed"] for c, r in per_cluster.items() if r["printed"]},
    }
    motd = {c: r["motd"] for c, r in per_cluster.items() if r["motd"]}
    if motd:
        out["motd"] = motd
        out["motd_note"] = ("The message of the day printed at login. Its announcements carry "
                            "their own dates and old ones stay in it: give the date with each.")
    ended = {c: r["ended_in"] for c, r in per_cluster.items() if r["ended_in"]}
    if ended:
        out["login_ends_session"] = {
            c: f"{f} ends the login here, as TRUBA does for a suspended or closed "
               "account: the text before it says why." for c, f in ended.items()}
    if any(r["box_not_read"] for r in per_cluster.values()):
        out["box_not_read"] = ("A login script tried to draw a box that could not be read "
                               "here; log in with a terminal to see it.")
    return out


def summary(r: dict[str, Any], limit: int = 2500) -> str:
    """TRUBA's messages in one block of text, for an error message."""
    parts = [f"[{b['title']}]\n{b['text']}" if b["title"] else b["text"] for b in r["boxes"]]
    if r["printed"]:
        parts.append(r["printed"])
    text = "\n\n".join(parts)
    return text if len(text) <= limit else text[:limit].rstrip() + "\n[cut]"
