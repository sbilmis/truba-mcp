"""Run fixed shell scripts on a TRUBA login node over SSH, as the user's own account.

Every script is sent on stdin to ``bash -l -s`` (a login shell, so that Slurm,
Lustre and the ``module`` command are set up as in an interactive session).
Arguments go on the command line, each one quoted. Two guards run before any
script:

* locally, ``ssh -G`` resolves the user SSH would log in as; ``root`` is refused;
* remotely, the script itself stops at once if ``id -u`` is 0.

Nothing here can elevate privileges: no sudo, no su, no admin commands.
"""

from __future__ import annotations

import asyncio
import os
import shlex
import signal
from dataclasses import dataclass
from pathlib import Path

DEFAULT_HOST = "172.16.6.11"  # arf-ui1; arf-ui2 .. arf-ui5 are 172.16.6.12 .. .15
MARKER = "__TRUBA_MCP_OUTPUT_BEGINS__"
ROOT_EXIT = 97
MAX_OUTPUT = 512 * 1024

# Runs first in every remote script. The marker separates our output from
# anything the user's login files print.
GUARD = f"""if [ "$(id -u)" = 0 ]; then
    echo "truba-mcp: refusing to run as root" >&2
    exit {ROOT_EXIT}
fi
echo {MARKER}
"""


def wrap(script: str) -> str:
    """The guard, then the script as one brace group with stdin from /dev/null.

    bash reads the whole group before running it, so a command that reads stdin
    cannot swallow the rest of the script.
    """
    return GUARD + "{\n" + script.rstrip("\n") + "\n} </dev/null\n"


class RemoteError(Exception):
    """A failure the model should see as a plain message."""


class LoginEnded(RemoteError):
    """The login shell ended before the script ran: TRUBA's login scripts end
    the session for a suspended or closed account."""


class _ConnectionFailed(Exception):
    """ssh exited with 255 before the script started."""

    def __init__(self, stderr: str) -> None:
        super().__init__(stderr)
        self.stderr = stderr


@dataclass
class Result:
    stdout: str
    stderr: str
    rc: int


def _tail(text: str, n: int = 1500) -> str:
    text = text.strip()
    return text if len(text) <= n else "..." + text[-n:]


def _without_ssh_notices(stderr: str) -> str:
    """Drop OpenSSH's '** WARNING ...' notices (e.g. about post-quantum key exchange)
    and the pseudo-terminal note: they are never the reason a connection failed."""
    return "\n".join(line for line in stderr.splitlines()
                     if not line.startswith("** ")
                     and not line.startswith("Pseudo-terminal will not be allocated"))


def explain_ssh_failure(host: str, stderr: str) -> str:
    """Turn an ssh exit-255 message into advice."""
    stderr = _without_ssh_notices(stderr)
    s = stderr.lower()
    if any(k in s for k in ("timed out", "no route to host", "network is unreachable",
                            "connection refused", "could not resolve")):
        return (f"Cannot reach the TRUBA login node {host}. Is the TRUBA VPN connected? "
                f"If it is, try another login node (172.16.6.11 to 172.16.6.15) with TRUBA_HOST. "
                f"ssh said: {_tail(stderr, 300)}")
    if "no answer from the login shell" in s:
        return (f"The TRUBA login node {host} did not answer, twice. Is the TRUBA VPN "
                f"connected? If it is, the login node may be overloaded: try another one "
                f"(172.16.6.11 to 172.16.6.15) with TRUBA_HOST.")
    if "permission denied" in s:
        return (f"SSH to {host} was refused: the key was not accepted, and this server cannot "
                f"type a password. Log in once from a terminal with your SSH key "
                f"(ssh {host}), then retry. ssh said: {_tail(stderr, 300)}")
    if "host key verification failed" in s or "remote host identification has changed" in s:
        return (f"SSH does not know the host key of {host} yet. Log in once from a terminal "
                f"(ssh {host}) and accept it, then retry.")
    if "connection closed by" in s:
        # Seen on a login node whose account check after the key is accepted
        # stalls or fails: it closes the login, sometimes only after ~90 s.
        return (f"The TRUBA login node {host} closed the connection during login, twice. "
                f"This is a problem on that login node, not with your key or the VPN. "
                f"Retry later, or use another login node (172.16.6.11 to 172.16.6.15) "
                f"with TRUBA_HOST. ssh said: {_tail(stderr, 300)}")
    return f"SSH to {host} failed: {_tail(stderr, 600)}"


class Remote:
    def __init__(self, host: str | None = None, multiplex: bool | None = None) -> None:
        self.host = host or os.environ.get("TRUBA_HOST") or DEFAULT_HOST
        if multiplex is None:
            # Windows' OpenSSH cannot share a connection (no ControlMaster).
            multiplex = (os.name != "nt" and
                         os.environ.get("TRUBA_MCP_NO_MUX", "") not in ("1", "true", "yes"))
        self.multiplex = multiplex
        self._user: str | None = None
        # How the script is started on the far side; tests replace both.
        # TERM=dumb: login files that call tput or clear stay quiet.
        self.shell = "TERM=dumb bash -l -s --"
        # Without the login files: for reading what they print (announcements).
        self.plain_shell = "TERM=dumb bash -s --"
        self.env: dict[str, str] | None = None
        self.connect_timeout = 25.0

    def command(self, remote_cmd: str) -> list[str]:
        return [*self.ssh_args(), self.host, remote_cmd]

    def ssh_args(self) -> list[str]:
        args = [
            "ssh", "-T",
            "-o", "BatchMode=yes",          # never wait for a password prompt
            "-o", "ConnectTimeout=10",
            # A connection killed by a VPN drop is noticed within ~10 s.
            "-o", "ServerAliveInterval=5",
            "-o", "ServerAliveCountMax=2",
        ]
        if self.multiplex:
            # One SSH connection, reused for 10 minutes: tools answer fast and
            # the login node sees one login, not one per call.
            control = Path.home() / ".ssh" / "truba-mcp-%C"
            args += ["-o", "ControlMaster=auto", "-o", f"ControlPath={control}",
                     "-o", "ControlPersist=600"]
        return args

    async def login_user(self) -> str:
        """The user SSH would log in as (from ``ssh -G``, no network)."""
        if self._user is None:
            proc = await asyncio.create_subprocess_exec(
                "ssh", "-G", self.host,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            out, err = await proc.communicate()
            user = ""
            for line in out.decode(errors="replace").splitlines():
                if line.startswith("user "):
                    user = line.split(None, 1)[1].strip()
                    break
            if proc.returncode != 0 or not user:
                raise RemoteError(f"Cannot resolve the SSH settings for {self.host}: "
                                  f"{_tail(err.decode(errors='replace'), 300)}")
            self._user = user
        return self._user

    async def run(self, script: str, args: tuple[str, ...] | list[str] = (),
                  timeout: float = 60, login: bool = True) -> Result:
        """Run a script, in a login shell unless login is False; retry once if
        the SSH connection itself failed.

        The retry is safe because every script this server sends only reads.
        """
        try:
            return await self._run_once(script, args, timeout, login)
        except _ConnectionFailed:
            await asyncio.sleep(2)
        try:
            return await self._run_once(script, args, timeout, login)
        except _ConnectionFailed as e:
            raise RemoteError(explain_ssh_failure(self.host, e.stderr)) from None

    async def _run_once(self, script: str, args: tuple[str, ...] | list[str],
                        timeout: float, login: bool = True) -> Result:
        user = await self.login_user()
        if user == "root":
            raise RemoteError("TRUBA_HOST logs in as root. This server works only through "
                              "your normal user account: set TRUBA_HOST=USERNAME@172.16.6.11.")

        remote_cmd = ((self.shell if login else self.plain_shell)
                      + "".join(" " + shlex.quote(a) for a in args))
        proc = await asyncio.create_subprocess_exec(
            *self.command(remote_cmd),
            env=self.env,
            start_new_session=True,   # its own process group: a timeout kills it all
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE)
        assert proc.stdin and proc.stdout and proc.stderr
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        # Two phases: the login shell must print the marker within
        # connect_timeout (else the connection is stuck, and a retry on a
        # fresh connection helps); then the command has until the deadline.
        connect_deadline = loop.time() + min(self.connect_timeout, timeout)
        feeder = asyncio.create_task(_feed(proc.stdin, wrap(script).encode()))
        err_task = asyncio.create_task(proc.stderr.read())
        marker = (MARKER + "\n").encode()
        buf, total, started = bytearray(), 0, False
        try:
            while True:
                limit = deadline if started else connect_deadline
                chunk = await asyncio.wait_for(proc.stdout.read(65536),
                                               max(0.01, limit - loop.time()))
                if not chunk:
                    break
                total += len(chunk)
                if len(buf) <= MAX_OUTPUT:
                    buf += chunk
                started = started or marker in buf
            await asyncio.wait_for(proc.wait(), max(0.01, deadline - loop.time()))
            err_b = await asyncio.wait_for(err_task, 5)
        except asyncio.TimeoutError:
            if proc.returncode is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                await proc.wait()
            err_task.cancel()
            if not started:
                await self.drop_connection()
                raise _ConnectionFailed(
                    f"no answer from the login shell within {self.connect_timeout:.0f} s")
            raise RemoteError(f"The command on {self.host} did not finish within "
                              f"{timeout:.0f} s. The login node may be busy, or the VPN "
                              "connection dropped.")
        finally:
            feeder.cancel()

        out = bytes(buf[:MAX_OUTPUT]).decode(errors="replace")
        err = err_b[-MAX_OUTPUT:].decode(errors="replace")
        rc = proc.returncode if proc.returncode is not None else -1

        if rc == 255 and not started:
            await self.drop_connection()
            raise _ConnectionFailed(err)
        if rc == ROOT_EXIT and "refusing to run as root" in err:
            raise RemoteError("The remote account is root (uid 0). This server refuses to "
                              "work as root: point TRUBA_HOST at your normal user account.")
        if not started and login:
            raise LoginEnded(f"The login shell on {self.host} ended before the command ran "
                             f"(exit {rc}). TRUBA's login scripts end the session for an "
                             f"account that is suspended or closed (for example: portal "
                             f"registration missing, jobs run on the login node, no active "
                             f"academic record). {_tail(err, 300)}".rstrip())
        if not started:
            raise RemoteError(f"The shell on {self.host} exited before the command ran "
                              f"(exit {rc}): {_tail(err, 600)}")
        out = out.split(MARKER + "\n", 1)[1]
        if total > MAX_OUTPUT:
            out += f"\n[output cut at {MAX_OUTPUT // 1024} KiB]"
        return Result(out, err, rc)

    async def drop_connection(self) -> None:
        """Close the shared SSH connection, which may be dead after a VPN drop."""
        if not self.multiplex:
            return
        try:
            proc = await asyncio.create_subprocess_exec(
                *self.ssh_args(), "-O", "exit", self.host,
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
            await asyncio.wait_for(proc.wait(), 5)
        except (OSError, asyncio.TimeoutError):
            pass


async def _feed(stdin: asyncio.StreamWriter, data: bytes) -> None:
    try:
        stdin.write(data)
        await stdin.drain()
        stdin.close()
    except (BrokenPipeError, ConnectionResetError):
        pass
