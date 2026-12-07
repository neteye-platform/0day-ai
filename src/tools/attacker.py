"""Attacker-container toolset for the Validator agent.

Gives the validator real command-line capability by provisioning a dedicated
Kali attacker container (``kalilinux/kali-rolling`` + ``kali-linux-headless``)
exposed via bounded shell/file tools that execute INSIDE it - so the agent can
run ``curl``/``nmap``/``sqlmap``/custom PoCs, draft a PoC script with a file
tool, run it, and read the evidence back for ``poc_payload``/``execution_logs``.

Design / lifecycle
------------------
- LAZY provisioning: importing this module never touches docker. Nothing is
  pulled, built, or started unless a validator actually calls a shell tool for
  the first time. The image is built once and shared (the Dockerfile content is
  md5-stamped in ``attacker/.build.hash``, mirroring utils.build_images), but
  EVERY validator gets its OWN container - named
  ``<attacker_container_name>-<agent_id>`` and running on the default bridge
  network - with its own host-backed bind mount at the container's ``/work``
  (host side ``<target_app>/.cache/validator/<agent_id>``). PoC files therefore
  never leak between validators nor accumulate across runs. A stale container
  of the same name is replaced; afterwards the running box is reused with zero
  build cost until the validator tears it down.
- BRIDGE + TARGET: the sandbox is published on all host interfaces and is
  reachable from both the host and the attacker container at the docker bridge
  gateway (e.g. 172.17.0.1). The preprocessor sets ``sandbox_url`` to that gateway
  URL for every validator path, so ``run_command`` shares one target address with
  the HTTP/browser tools, and every ``run_command`` result echoes it as a
  ``SHELL TARGET`` header.
- FAIL OPEN: if docker is absent, the daemon is down, the image cannot be
  built, or the container cannot start, the tools report "attacker container
  unavailable" and the validator continues with its HTTP/browser tools.
- The docker CLI is shelled out via ``subprocess`` (bounded by explicit
  timeouts), matching the sandbox tooling in utils.py. Thread-safe: the lazy
  boot is guarded by a lock so concurrent validators never double-build.
"""

import hashlib
import logging
import os
import re
import shlex
import socket
import subprocess
import threading
from pathlib import Path
from typing import Annotated

from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState

import settings

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
ATTACKER_DIR = _REPO_ROOT / "docker" / "attacker"
ATTACKER_DOCKERFILE = ATTACKER_DIR / "Dockerfile"
# Caps on reading attacker files back into the LLM.
ATTACKER_FILEREAD_MAX_LINES = 150
ATTACKER_FILEREAD_MAX_BYTES = 1_000_000


OWNER_LABEL = "vulnscan.owner"


def _owner_id() -> str:
    """Owner stamp for containers this process starts: ``<pid>@<hostname>``."""
    return f"{os.getpid()}@{socket.gethostname()}"


def _owner_alive(owner: str) -> bool:
    """False only when the stamp is a dead pid on this host; anything we cannot
    prove dead (other host, unparsable) counts as alive so it is never swept."""
    pid_s, _, host = owner.partition("@")
    if not pid_s.isdigit() or host != socket.gethostname():
        return True
    try:
        os.kill(int(pid_s), 0)
    except ProcessLookupError:
        return False
    except OSError:  # PermissionError: exists, another user
        return True
    return True


def abandoned_containers(ps_output: str) -> list[str]:
    """Names from ``name<TAB>owner`` lines whose owner is gone (or unstamped)."""
    out = []
    for line in ps_output.splitlines():
        name, _, owner = line.partition("\t")
        name, owner = name.strip(), owner.strip()
        if name and (not owner or not _owner_alive(owner)):
            out.append(name)
    return out


class AttackerManager:
    """Thread-safe owner of the per-validator attacker containers (lazy boot).

    The Kali image is built once and shared by every validator, but each
    validator gets its OWN container named ``<attacker_container_name>-<agent_id>``
    with a host-backed bind mount at the container's ``/work``
    (``<target_app>/.cache/validator/<agent_id>``). Containers are created on
    the first shell-tool call of a validator and removed when that validator
    finishes (terminal tools / loop fallback).
    """

    def __init__(self):
        self._containers: dict[str, str] = {}
        self._lock = threading.RLock()
        self._boot_lock = threading.Lock()
        self._image = None
        self._disabled = False
        self._disabled_reason = None

    # -- availability ------------------------------------------------------

    def _blocked(self) -> bool:
        return self._disabled or not getattr(settings, "attacker_enabled", True)

    @staticmethod
    def _docker_available() -> bool:
        try:
            subprocess.run(
                ["docker", "version"],
                capture_output=True,
                text=True,
                check=False,
                timeout=10,
            )
            return True
        except (OSError, subprocess.SubprocessError, subprocess.TimeoutExpired):
            return False

    def unavailable_msg(self) -> str:
        reason = self._disabled_reason or (
            "docker is unavailable or the attacker image could not be built/started"
        )
        return (
            "Error: The attacker container is unavailable in this environment "
            f"({reason}). The HTTP/browser validation tools remain available."
        )

    # -- per-agent identity ---------------------------------------------------

    @staticmethod
    def _agent_id(state) -> str:
        return (state.get("agent_id") if isinstance(state, dict) else None) or "default"

    @staticmethod
    def _container_name_for(agent_id: str) -> str:
        base = getattr(settings, "attacker_container_name", "vulnscan-kali-attacker")
        return f"{base}-{agent_id}"

    @staticmethod
    def _host_workdir_for(agent_id: str) -> Path:
        """Host directory bind-mounted at this validator's container /work."""
        return settings.cache_dir / "validator" / agent_id

    # -- lazy provisioning ---------------------------------------------------

    def ensure(self, state) -> str | None:
        """Ensure THIS validator's attacker container exists and is running.

        Idempotent and thread-safe. Returns the container name or None (fail
        open) with ``_disabled``/``_disabled_reason`` set. The shared image is
        built at most once; the per-agent container is started lazily on the
        first shell-tool call and reused until ``close_agent_sessions``.
        """
        if self._blocked():
            return None

        agent_id = self._agent_id(state)
        name = self._container_name_for(agent_id)

        # Fast path: this agent's container is already up.
        with self._lock:
            if self._containers.get(agent_id) == name and self._running(name):
                return name

        if not self._ensure_image():
            return None

        with self._lock:
            if self._running(name):
                self._containers[agent_id] = name
                return name
            if not self._start_container(
                self._image, name, self._host_workdir_for(agent_id)
            ):
                self._disable(f"container '{name}' could not be started")
                return None
            self._containers[agent_id] = name
            return name

    def close_agent_sessions(self, agent_id: str | None) -> None:
        """Stop and remove this validator's attacker container (fail open).

        Called from the validator's terminal tools and loop fallback so
        per-validator containers do not accumulate across the run.
        """
        agent_id = agent_id or "default"
        with self._lock:
            name = self._containers.pop(agent_id, None)
        if not name:
            return
        try:
            subprocess.run(
                ["docker", "rm", "-f", name],
                capture_output=True,
                text=True,
                check=False,
                timeout=60,
            )
            logger.info("Removed attacker container '%s'.", name)
        except (OSError, subprocess.SubprocessError, subprocess.TimeoutExpired):
            # Best-effort teardown: the container may already be gone.
            pass

    def sweep_stale_containers(self) -> None:
        """Remove abandoned per-agent attacker containers from earlier runs.

        A force-killed pipeline (2nd Ctrl+C / SIGTERM) exits before
        ``close_agent_sessions`` can run, leaving ``<prefix>-<agent_id>``
        boxes up. Another scan may share the prefix on this docker daemon, so
        only containers whose owner stamp (``pid@hostname`` label) names a
        dead process on THIS host are removed; foreign-host owners and live
        pids are left alone. Containers with no stamp predate the label (no
        live current-version scan creates one) and are treated as abandoned.
        Fail open - docker absent means nothing to sweep.
        """
        base = getattr(settings, "attacker_container_name", "vulnscan-kali-attacker")
        try:
            found = subprocess.run(
                [
                    "docker",
                    "ps",
                    "-a",
                    "--filter",
                    # docker's name filter is a partial regex match: anchor it.
                    f"name=^/?{re.escape(base)}-",
                    "--format",
                    f'{{{{.Names}}}}\t{{{{.Label "{OWNER_LABEL}"}}}}',
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
            names = abandoned_containers(found.stdout)
            for name in names:
                subprocess.run(
                    ["docker", "rm", "-f", name],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=60,
                )
            if names:
                logger.info(
                    "Swept %d stale attacker container(s): %s",
                    len(names),
                    ", ".join(names),
                )
        except (OSError, subprocess.SubprocessError, subprocess.TimeoutExpired):
            # Best-effort sweep: docker may be absent; leftovers are swept next start.
            pass

    def _disable(self, reason: str):
        self._disabled = True
        self._disabled_reason = reason
        logger.warning("Attacker container unavailable: %s", reason)

    @staticmethod
    def _running(name: str) -> bool:
        try:
            r = subprocess.run(
                ["docker", "inspect", "-f", "{{.State.Running}}", name],
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
            return r.returncode == 0 and r.stdout.strip() == "true"
        except (OSError, subprocess.SubprocessError, subprocess.TimeoutExpired):
            return False

    # -- image build (hash-cached, like utils.build_images) -------------------

    @staticmethod
    def _image_exists(image: str) -> bool:
        try:
            r = subprocess.run(
                ["docker", "image", "inspect", image],
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
            return r.returncode == 0
        except (OSError, subprocess.SubprocessError, subprocess.TimeoutExpired):
            return False

    def _dockerfile_hash(self) -> str:
        digest = hashlib.md5()
        try:
            if ATTACKER_DOCKERFILE.is_file():
                digest.update(ATTACKER_DOCKERFILE.read_bytes())
        except OSError:
            # Unreadable Dockerfile hashes as empty, which only forces a rebuild.
            pass
        return digest.hexdigest()

    def _ensure_image(self) -> bool:
        """Build the shared attacker image at most once (thread-safe)."""
        if self._image is not None:
            return True
        with self._boot_lock:
            if self._image is not None:
                return True
            if not self._docker_available():
                self._disable("docker is not installed or the daemon is not running")
                return False
            image = getattr(
                settings, "attacker_image_tag", "vulnscan-kali-attacker:latest"
            )
            if not self._build_image(image):
                self._disable(f"image '{image}' could not be built")
                return False
            self._image = image
            return True

    def _build_image(self, image: str) -> bool:
        digest = self._dockerfile_hash()
        stamp = ATTACKER_DIR / ".build.hash"
        if (
            not getattr(settings, "force_rebuild", False)
            and self._image_exists(image)
            and stamp.is_file()
            and stamp.read_text().strip() == digest
        ):
            logger.info("Reusing attacker image %s (Dockerfile unchanged).", image)
            return True

        try:
            build = subprocess.run(
                [
                    "docker",
                    "build",
                    "-t",
                    image,
                    "-f",
                    str(ATTACKER_DOCKERFILE),
                    str(ATTACKER_DIR),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=int(getattr(settings, "attacker_build_timeout", 3600)),
            )
        except (OSError, subprocess.SubprocessError, subprocess.TimeoutExpired) as e:
            logger.warning("Attacker image build failed: %s", e)
            return False
        if build.returncode != 0:
            logger.warning("Attacker image build failed: %s", build.stderr[-2000:])
            return False
        try:
            stamp.write_text(digest)
        except OSError:
            # A missing stamp only costs a rebuild on the next run.
            pass
        return True

    # -- container start -------------------------------------------------------

    @staticmethod
    def _start_container(image: str, name: str, host_dir: Path) -> bool:
        # Replace any stale container holding this pinned name.
        try:
            subprocess.run(
                ["docker", "rm", "-f", name],
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
        except (OSError, subprocess.SubprocessError, subprocess.TimeoutExpired):
            # No stale container to replace, or docker will report the real error on run.
            pass
        # Bind-mount this validator's own host directory at the container's
        # workdir, so PoC files never leak between validators nor accumulate
        # across runs. Docker does not create subdirs of a bind mount, so the
        # host directory must exist before `docker run`. The `:z` label suffix
        # is mandatory on SELinux-enforcing hosts (docker's selinux plugin is
        # active): without it the bind mounts fine but every access from
        # inside the container - even as root - fails with EACCES, because the
        # host dir lacks a container_file_t label. `:z` (shared, not `:Z`) is
        # safe here: the directory is this validator's private per-agent
        # workdir, and it survives container replacement across runs.
        mount_target = getattr(settings, "attacker_workdir", "/work")
        try:
            host_dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            logger.warning("Could not create attacker workdir %s: %s", host_dir, e)
            return False
        try:
            run = subprocess.run(
                [
                    "docker",
                    "run",
                    "-d",
                    "--name",
                    name,
                    # Full capability set: on SELinux-enforcing hosts Docker's
                    # default caps make nmap's kernel-level scans fail to even
                    # exec ("Operation not permitted"), and many pentest tools
                    # (raw sockets, pcap, ptrace) need more than the defaults.
                    # The container stays namespaced and unprivileged - ALL
                    # applies inside its own namespaces only.
                    "--cap-add",
                    "ALL",
                    # Owner stamp so another scan's startup sweep can tell this
                    # live box from an abandoned one.
                    "--label",
                    f"{OWNER_LABEL}={_owner_id()}",
                    "-v",
                    f"{host_dir.resolve()}:{mount_target}:z",
                    image,
                    "sleep",
                    "infinity",
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=60,
            )
        except (OSError, subprocess.SubprocessError, subprocess.TimeoutExpired) as e:
            logger.warning("Attacker container start failed: %s", e)
            return False
        if run.returncode != 0:
            logger.warning("Attacker container start failed: %s", run.stderr.strip())
            return False
        logger.info(
            "Started attacker container '%s' from image %s (workdir %s -> %s).",
            name,
            image,
            host_dir,
            mount_target,
        )
        return True


manager = AttackerManager()


# -- executor -------------------------------------------------------------------


def _contains_workdir(path: str) -> Path | None:
    """Resolve an attacker-side path and confine it to the workdir tree."""
    base = Path(getattr(settings, "attacker_workdir", "/work"))
    raw = Path(path)
    candidate = raw if raw.is_absolute() else base / raw
    normalized = Path(os.path.normpath(str(candidate)))
    if os.path.abspath(str(normalized)) != str(normalized) or normalized == base:
        # Reject escapes (..) and the workdir root itself.
        return None
    if str(base) == os.path.commonpath([str(base), str(normalized)]):
        return normalized
    return None


def _exec_input(
    name: str,
    argv: list[str],
    *,
    input_bytes: bytes | None = None,
    timeout: int,
    max_chars: int,
) -> tuple[int, str, bool]:
    """Run ``docker exec`` in the attacker container; return (exit_code, out, truncated)."""
    try:
        result = subprocess.run(
            argv,
            input=input_bytes,
            capture_output=True,
            check=False,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return (
            124,
            f"[COMMAND TIMED OUT after {timeout}s; the process was killed.]",
            False,
        )
    except (OSError, subprocess.SubprocessError) as e:
        return 255, f"[docker exec failed: {e}]", False

    def _decode(data) -> str:
        try:
            return data.decode("utf-8", errors="replace")
        except (AttributeError, UnicodeDecodeError):
            return ""

    stdout = _decode(result.stdout)
    stderr = _decode(result.stderr)
    out = stdout
    if stderr:
        out += f"\n--- STDERR ---\n{stderr}"
    truncated = False
    if len(out) > max_chars:
        out = out[:max_chars]
        out += f"\n\n... [OUTPUT TRUNCATED at {max_chars} chars] ..."
        truncated = True
    return result.returncode, out, truncated


@tool
def run_command(
    command: str,
    state: Annotated[dict, InjectedState],
    workdir: str = "/work",
    timeout: int | None = None,
) -> str:
    """
    Runs a shell command INSIDE the dedicated Kali attacker container
    (kalilinux/kali-rolling with the kali-linux-headless tool suite installed:
    nmap, sqlmap, curl, netcat, Burp-light tooling, password/exploit helpers,
    etc.). Use this to actively probe the sandbox with real tools, run or debug
    a PoC, or retrieve evidence that HTTP/browser tools cannot (e.g. raw TCP,
    TLS fingerprinting, payload fuzzing).

    Commands run as user 'kali'. Passwordless sudo is available if elevated
    privileges are required.

    The sandbox application is published on all host interfaces and is reachable
    from inside the attacker container through the IP address of the ``sandbox_url``

    You have your OWN isolated /work directory: files you create persist across
    your calls but are never shared with other validators.

    Args:
        command (str): The shell command to run, e.g.
            "curl -sS -v http://<SHELL TARGET>/api/export?title=OR+1=1" or
            "nmap -sV -p- <SHELL TARGET host>".
        workdir (str): Directory to run the command in inside your container.
            Defaults to /work (your own isolated workdir).
        timeout (int): Max seconds for this command (default and hard cap come
            from settings.attacker_command_timeout).
    """
    name = manager.ensure(state)
    if not name:
        return manager.unavailable_msg()

    eff_timeout = int(timeout or getattr(settings, "attacker_command_timeout", 60))
    eff_timeout = min(
        eff_timeout, int(getattr(settings, "attacker_command_timeout", 60))
    )
    max_chars = int(getattr(settings, "attacker_output_max_chars", 8000))

    cwd = (workdir or str(Path(getattr(settings, "attacker_workdir", "/work")))).strip()
    if not cwd.startswith("/"):
        cwd = f"/{cwd}"

    argv = ["docker", "exec", "-w", cwd, name, "/bin/bash", "-lc", command]
    exit_code, out, truncated = _exec_input(
        name, argv, timeout=eff_timeout, max_chars=max_chars
    )
    return (
        f"ATTACKER SHELL (workdir {cwd}, exit code: {exit_code}{', output truncated' if truncated else ''})\n"
        f"{out}"
    )


@tool
def write_attacker_file(
    file_path: str,
    content: str,
    state: Annotated[dict, InjectedState],
    mode: str = "0600",
) -> str:
    """
    Writes text into a file INSIDE the Kali attacker container, confined to your
    own isolated workdir. Use this to draft a PoC script (e.g. main.py) before
    running it with run_command, or to save payload lists for fuzzing. The file
    can be read back with read_attacker_file.

    Args:
        file_path (str): Path relative to your workdir (e.g.
            'pocs/exploit.py'; subdirectories are created automatically).
        content (str): The full text to write (UTF-8).
        mode (str): Octal permission bits, e.g. '0600' or '0755' for scripts.
    """
    name = manager.ensure(state)
    if not name:
        return manager.unavailable_msg()
    target = _contains_workdir(file_path)
    if target is None:
        return (
            f"Error: '{file_path}' must resolve to a path inside the attacker "
            "workdir (/work). Absolute and '..' escape paths are not allowed."
        )
    target_s = str(target)
    mkdir_cmd = f"mkdir -p {shlex.quote(str(Path(target_s).parent))}"
    _exec_input(
        name,
        ["docker", "exec", name, "/bin/bash", "-lc", mkdir_cmd],
        timeout=30,
        max_chars=2000,
    )
    write_cmd = f"cat > {shlex.quote(target_s)} && chmod {mode} {shlex.quote(target_s)}"
    exit_code, out, _truncated = _exec_input(
        name,
        ["docker", "exec", "-i", name, "/bin/bash", "-lc", write_cmd],
        input_bytes=content.encode("utf-8", errors="replace"),
        timeout=30,
        max_chars=2000,
    )
    if exit_code != 0:
        return f"Error writing '{file_path}':\n{out}"
    return f"Wrote {len(content.encode('utf-8'))} bytes to attacker file '{target_s}' (mode {mode})."


@tool
def read_attacker_file(
    file_path: str,
    state: Annotated[dict, InjectedState],
    start_line: int = 1,
    end_line: int | None = None,
) -> str:
    """
    Reads a line range of a file inside the Kali attacker container, confined
    to your own isolated workdir and capped like the source reader at 150 lines
    per call. Use this to inspect a saved PoC script or read back captured
    evidence that run_command produced (e.g. a written request/response file) to
    include in poc_payload / execution_logs.

    Args:
        file_path (str): Path relative to your workdir (e.g.
            'pocs/exploit.py').
        start_line (int): First line to read, 1-indexed and inclusive.
        end_line (int): Last line to read, 1-indexed and inclusive. Defaults to
            the end of the file (or the 150-line cap).
    """
    name = manager.ensure(state)
    if not name:
        return manager.unavailable_msg()
    target = _contains_workdir(file_path)
    if target is None:
        return (
            f"Error: '{file_path}' must resolve to a path inside the attacker "
            "workdir (/work). Absolute and '..' escape paths are not allowed."
        )
    target_s = str(target)
    try:
        result = subprocess.run(
            ["docker", "exec", name, "cat", target_s],
            capture_output=True,
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError, subprocess.TimeoutExpired) as e:
        return f"Error reading attacker file '{file_path}': {e}"
    if result.returncode != 0:
        err = result.stderr.decode("utf-8", errors="replace").strip()
        return f"Error: cannot read '{file_path}' inside the attacker container: {err}"
    text = result.stdout.decode("utf-8", errors="replace")
    if len(text) > ATTACKER_FILEREAD_MAX_BYTES:
        return (
            f"Error: '{file_path}' is too large to page "
            f"(> {ATTACKER_FILEREAD_MAX_BYTES} bytes); use run_command "
            "with head/tail/grep instead."
        )
    lines = text.splitlines()
    total = len(lines)
    if total == 0:
        return f"Attacker file '{file_path}' is empty (0 lines)."

    requested_start = start_line
    start_line = max(start_line, 1)
    if start_line > total:
        return (
            f"Error: start_line {requested_start} is beyond the end of "
            f"'{file_path}' (file has {total} lines)."
        )
    requested_end = end_line if end_line is not None else total
    if requested_end < start_line:
        return (
            f"Error: end_line ({requested_end}) is smaller than start_line "
            f"({start_line})."
        )
    end = min(requested_end, total)
    truncated = False
    if end - start_line + 1 > ATTACKER_FILEREAD_MAX_LINES:
        end = start_line + ATTACKER_FILEREAD_MAX_LINES - 1
        truncated = True

    body = "".join(
        f"{i:>6}: {line}"
        for i, line in enumerate(lines[start_line - 1 : end], start_line)
    )
    header = f"Attacker file: {target_s} (lines {start_line}-{end} of {total})\n"
    if truncated:
        body += (
            f"\n... [TRUNCATED: requested lines {requested_start}-{requested_end} "
            f"exceeds the {ATTACKER_FILEREAD_MAX_LINES}-line limit. Showed lines "
            f"{start_line}-{end}. Call read_attacker_file again with "
            f"start_line={end + 1} to continue.] ..."
        )
    return f"{header}\n{body}"


# -- host-facing helper for tools.send_http_request --------------------------------
# send_http_request runs on the host, but files the attacker references are written
# INSIDE the attacker container under the workdir. This lets the HTTP tool read
# those bytes out of the container so a PoC payload can be uploaded via
# files=... even though the request itself is issued from the host.


def read_attacker_file_bytes(file_path: str, state=None) -> bytes | None:
    """Read a whole file from THIS validator's attacker container as raw bytes, or None.

    Only paths confined to the attacker workdir are considered (non-workdir paths
    never touch docker and keep the lazy-provisioning contract). ``state``
    identifies the calling validator so the correct per-agent container is read.
    Returns None when the attacker container is unavailable or the file cannot
    be read.
    """
    target = _contains_workdir(file_path)
    if target is None:
        return None
    name = manager.ensure(state)
    if not name:
        return None
    try:
        result = subprocess.run(
            ["docker", "exec", name, "cat", str(target)],
            capture_output=True,
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    return result.stdout
