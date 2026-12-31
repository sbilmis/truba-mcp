"""Reservations on a cluster (planned maintenance, and nodes kept for others),
and what they mean for a job that would start now.

scontrol show reservation lists them, unless Slurm hides them: with
"reservations" in PrivateData a user sees only the reservations they may use,
and a maintenance (Users=root) is not one of them. ARF hides them and ARF-ACC
does not (checked 2026-12-30); SCRIPT reads PrivateData each time, so the
tools say when they cannot see a maintenance instead of saying there is none.

A reservation holds a set of nodes from its start to its end; a job that needs
those nodes starts only if it ends before the reservation begins, so a long
time limit can keep it waiting until the reservation is over. Partitions share
nodes on TRUBA (all of orfoz is also in debug), so reservations are matched to
partitions node by node. None existed when this was written (2026-12-25): the
format is Slurm 23.02's, tested offline.

Pure functions; SCRIPT is run on the cluster by the server's tools.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from .failures import span

# Appended to a tool's remote script. Nothing more than the date (and whether
# reservations are hidden) is printed when there are none.
SCRIPT = r"""echo "@@RESVNOW"; date '+%Y-%m-%dT%H:%M:%S'
case ,$(scontrol show config 2>/dev/null | sed -n 's/^PrivateData *= *//p' | tr -d ' '), in
    *,reservations,*|*,all,*) echo "@@RESVHIDDEN" ;;
esac
resv=$(scontrol show reservation -o 2>/dev/null | grep '^ReservationName=')
if [ -n "$resv" ]; then
    echo "@@RESV"; printf '%s\n' "$resv"
    printf '%s\n' "$resv" | sed -n 's/^ReservationName=\([^ ]*\) .* Nodes=\([^ ]*\) .*/\1 \2/p' |
    while read -r rname rnodes; do
        case $rnodes in ""|"(null)") continue ;; esac
        echo "@@RESVNODES $rname"; scontrol show hostnames "$rnodes" 2>/dev/null
    done
    echo "@@NODEPART"; sinfo -h -N -o '%N %R' 2>/dev/null
    echo "@@RESVME"; id -un
    sacctmgr -nP show assoc user="$(id -un)" format=account 2>/dev/null | sort -u
fi
"""

TIME_FORMAT = "%Y-%m-%d %H:%M"

# check_job_script mentions that a maintenance cannot be seen only for a job
# this long or longer; a shorter one rarely runs into one.
UNSEEN_FROM_S = 86400


def hidden_text(where: str) -> str:
    return (f"On {where}, Slurm shows a user only the reservations they may use, so a "
            "planned maintenance there does not show here.")


def _when(text: str) -> datetime | None:
    try:
        return datetime.fromisoformat(text.strip())
    except ValueError:
        return None


def _names(text: str) -> list[str]:
    text = text.strip()
    return [] if text in ("", "(null)") else [n for n in text.split(",") if n]


def _allowed(names: list[str], mine: set[str]) -> bool | None:
    """Whether a Users= or Accounts= list lets one of mine in; None if it is
    empty. A list of only "-name" entries lets in everyone but those."""
    if not names:
        return None
    plus = {n for n in names if not n.startswith("-")}
    if plus:
        return bool(plus & mine)
    return not ({n[1:] for n in names} & mine)


@dataclass
class Reservation:
    name: str
    start: datetime | None
    end: datetime | None
    state: str
    flags: set[str]
    users: list[str]
    accounts: list[str]
    comment: str
    nodes: set[str] = field(default_factory=set)
    for_you: bool = False

    @property
    def maintenance(self) -> bool:
        return "MAINT" in self.flags


@dataclass
class Snapshot:
    now: datetime | None
    reservations: list[Reservation]
    partition_nodes: dict[str, set[str]]
    hidden: bool = False    # Slurm shows only the reservations the user may use


def keyvalues(line: str) -> dict[str, str]:
    """One line of scontrol show ... -o: Key=Value pairs, values may hold spaces."""
    return {k: v for k, v in re.findall(
        r"(\S+?)=(.*?)(?=\s+[A-Za-z][A-Za-z0-9_:/]*=|$)", line.strip())}


def parse(sections: dict[str, str]) -> Snapshot:
    """What SCRIPT printed, split into sections by the server."""
    now = _when(sections.get("RESVNOW", ""))
    me = [l.strip() for l in sections.get("RESVME", "").splitlines() if l.strip()]
    user, accounts = (me[0], set(me[1:])) if me else ("", set())
    parts: dict[str, set[str]] = {}
    for line in sections.get("NODEPART", "").splitlines():
        bits = line.split()
        if len(bits) == 2:
            parts.setdefault(bits[1], set()).add(bits[0])
    found = []
    for line in sections.get("RESV", "").splitlines():
        kv = keyvalues(line)
        if "ReservationName" not in kv:
            continue
        users, accts = _names(kv.get("Users", "")), _names(kv.get("Accounts", ""))
        by_user = _allowed(users, {user} if user else set())
        by_account = _allowed(accts, accounts)
        comment = kv.get("Comment", "")
        r = Reservation(
            name=kv["ReservationName"], start=_when(kv.get("StartTime", "")),
            end=_when(kv.get("EndTime", "")), state=kv.get("State", ""),
            flags=set(_names(kv.get("Flags", ""))), users=users, accounts=accts,
            comment="" if comment == "(null)" else comment,
            nodes={n.strip() for n in sections.get(f"RESVNODES {kv['ReservationName']}",
                                                   "").splitlines() if n.strip()},
            for_you=bool(by_user) or bool(by_account))
        found.append(r)
    return Snapshot(now, found, parts, hidden="RESVHIDDEN" in sections)


def _in_force(r: Reservation, now: datetime | None) -> bool:
    return r.end is None or now is None or r.end > now


def summary(snap: Snapshot) -> list[dict[str, Any]]:
    """Reservations not yet over, with the share of each partition's nodes."""
    out = []
    for r in snap.reservations:
        if not _in_force(r, snap.now):
            continue
        item: dict[str, Any] = {
            "name": r.name, "maintenance": r.maintenance,
            "start": r.start.strftime(TIME_FORMAT) if r.start else "",
            "end": r.end.strftime(TIME_FORMAT) if r.end else "",
            "under_way": r.state == "ACTIVE", "you_may_use_it": r.for_you,
            "partitions": {p: f"{len(r.nodes & n)} of {len(n)} nodes"
                           for p, n in sorted(snap.partition_nodes.items()) if r.nodes & n},
        }
        if r.comment:
            item["comment"] = r.comment
        if r.for_you:
            item["note"] = f"Kept for you or your account: run in it with --reservation={r.name}."
        out.append(item)
    return out


def effects(snap: Snapshot, partition: str, seconds: int | None) -> list[dict[str, Any]]:
    """The reservations that a job on partition with this time limit would run
    into if it started now (it may use only reservations kept for it)."""
    now = snap.now
    nodes = snap.partition_nodes.get(partition, set())
    if now is None or not nodes:
        return []
    job_end = now + timedelta(seconds=seconds or 0)
    out = []
    for r in snap.reservations:
        if r.for_you or not r.start or not _in_force(r, now) or r.start >= job_end:
            continue
        hit = len(r.nodes & nodes)
        if not hit:
            continue
        what = "maintenance" if r.maintenance else f"reservation {r.name}"
        start, end = r.start.strftime(TIME_FORMAT), r.end.strftime(TIME_FORMAT) if r.end else "?"
        total = len(nodes)
        if hit == total and r.start <= now:
            text = (f"The {what} under way until {end} holds all {total} nodes of "
                    f"{partition}: no job starts there before it ends.")
        elif hit == total:
            text = (f"The {what} from {start} to {end} holds all {total} nodes of "
                    f"{partition}. A job with this time limit"
                    + (f" ({span(seconds)})" if seconds else "")
                    + f" started now would still run at {start}, so Slurm keeps it waiting "
                    f"until {end}.")
            before = (r.start - now).total_seconds()
            if before >= 600:
                text += (f" With a time limit under {span(before)} it could start, and end, "
                         "before the maintenance." if r.maintenance else
                         f" With a time limit under {span(before)} it could run before it.")
        elif r.start <= now:
            text = (f"The {what} under way until {end} holds {hit} of the {total} nodes of "
                    f"{partition}: until then, jobs there run on the other {total - hit}.")
        else:
            text = (f"The {what} from {start} to {end} holds {hit} of the {total} nodes of "
                    f"{partition}: a job running into it can use only the other "
                    f"{total - hit}.")
        out.append({"reservation": r.name, "maintenance": r.maintenance, "start": start,
                    "end": end, "nodes_held": hit, "partition_nodes": total, "effect": text})
    return out
