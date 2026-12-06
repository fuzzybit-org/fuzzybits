"""Idle / load guards. Fail open to ``inconclusive`` rather than reporting noise."""

from __future__ import annotations

import os
import shlex
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:
    # Windows has no flock. The harness runs on Linux hosts, but tests import its modules
    # on every platform, so only a local lock attempt fails there.
    fcntl = None  # type: ignore[assignment]

DEFAULT_LOAD_FRACTION = 0.50
DEFAULT_RETRIES = 6
DEFAULT_RETRY_S = 15.0


class GuardError(RuntimeError):
    """Host is too busy to time."""


def _run(cmd: Sequence[str], *, timeout: float = 30.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(list(cmd), check=False, capture_output=True, text=True, timeout=timeout)


def docker_prefix(context: str | None) -> list[str]:
    if context:
        return ["docker", "--context", context]
    return ["docker"]


def host_nproc(context: str | None) -> int:
    proc = _run([*docker_prefix(context), "run", "--rm", "alpine:3.20", "nproc"])
    if proc.returncode != 0:
        raise GuardError(f"nproc failed: {proc.stderr.strip()}")
    return int(proc.stdout.strip())


def host_loadavg(context: str | None) -> tuple[float, float, float]:
    proc = _run(
        [*docker_prefix(context), "run", "--rm", "alpine:3.20", "cat", "/proc/loadavg"]
    )
    if proc.returncode != 0:
        raise GuardError(f"loadavg failed: {proc.stderr.strip()}")
    parts = proc.stdout.split()
    return float(parts[0]), float(parts[1]), float(parts[2])


def _nvidia_smi_cmd(
    context: str | None,
    gpus: str,
    args: Sequence[str],
    *,
    cuda_image: str = "nvidia/cuda:12.8.1-base-ubuntu24.04",
    pid_host: bool = True,
) -> list[str]:
    cmd = [*docker_prefix(context), "run", "--rm", "--gpus", gpus]
    if pid_host:
        cmd += ["--pid", "host"]
    cmd += ["--entrypoint", "nvidia-smi", cuda_image, *args]
    return cmd


def _run_nvidia_smi(
    context: str | None,
    gpus: str,
    args: Sequence[str],
    *,
    cuda_image: str = "nvidia/cuda:12.8.1-base-ubuntu24.04",
) -> subprocess.CompletedProcess[str]:
    proc = _run(_nvidia_smi_cmd(context, gpus, args, cuda_image=cuda_image, pid_host=True))
    if proc.returncode == 0:
        return proc
    err = (proc.stderr or "").lower()
    if "pid" in err or "permission" in err or "unknown flag" in err:
        return _run(_nvidia_smi_cmd(context, gpus, args, cuda_image=cuda_image, pid_host=False))
    return proc


def _parse_mib(text: Any) -> float | None:
    if text is None:
        return None
    token = str(text).strip().lower().replace("mib", "").replace("mb", "").strip()
    token = token.split()[0] if token else ""
    try:
        return float(token)
    except ValueError:
        return None


def _format_mib(mib: float) -> str:
    if mib >= 1024.0:
        return f" {mib / 1024.0:.1f} GiB"
    return f" {mib:.0f} MiB"


def _display_name(process_name: str, pid: str, cmdline: str = "") -> str:
    skip = {"", "[not found]", "[n/a]", "n/a", "python", "python3", "python3.12", "bash", "sh"}
    for source in (process_name, cmdline):
        if str(source).strip().lower() in skip:
            continue
        for token in str(source).split():
            if token == "-c":
                break  # the rest is inline code
            path = Path(token)
            base = path.name.strip()
            if base.lower() in skip:
                # /app/server/.venv/bin/python3 -> "server"
                if ".venv" in path.parts and path.parts.index(".venv") >= 2:
                    return path.parts[path.parts.index(".venv") - 1]
                continue
            if not base.startswith("-"):
                return base
    return f"pid {pid}" if pid else "unknown"


def _pid_cmdlines(context: str | None, pids: Sequence[str]) -> dict[str, str]:
    found: dict[str, str] = {}
    missing: list[str] = []
    for pid in pids:
        path = Path(f"/proc/{pid}/cmdline")
        try:
            raw = path.read_bytes().replace(b"\x00", b" ").decode("utf-8", "replace").strip()
        except OSError:
            raw = ""
        if raw:
            found[pid] = raw
        else:
            missing.append(pid)
    if not missing:
        return found
    script = " ; ".join(
        f'printf "PID {pid} "; tr "\\0" " " < /proc/{pid}/cmdline 2>/dev/null; echo'
        for pid in missing
    )
    proc = _run(
        [*docker_prefix(context), "run", "--rm", "--pid", "host", "alpine:3.20", "sh", "-c", script]
    )
    if proc.returncode != 0:
        return found
    current: str | None = None
    for line in proc.stdout.splitlines():
        line = line.strip()
        if line.startswith("PID "):
            rest = line[4:]
            pid, _, cmd = rest.partition(" ")
            current = pid.strip()
            cmd = cmd.strip()
            if current and cmd:
                found[current] = cmd
                current = None
    return found


def gpu_compute_apps(
    context: str | None,
    *,
    gpus: str,
    cuda_image: str = "nvidia/cuda:12.8.1-base-ubuntu24.04",
) -> list[dict[str, str]]:
    proc = _run_nvidia_smi(
        context,
        gpus,
        [
            "--query-compute-apps=gpu_uuid,gpu_bus_id,pid,process_name,used_gpu_memory",
            "--format=csv,noheader",
        ],
        cuda_image=cuda_image,
    )
    if proc.returncode != 0:
        # Empty query with no apps sometimes exits 0 with empty stdout; a real failure is fatal.
        err = (proc.stderr or "").strip()
        if "NVIDIA-SMI has failed" in err or "couldn't communicate" in err.lower():
            raise GuardError(f"nvidia-smi failed: {err}")
        if proc.stdout.strip():
            raise GuardError(f"nvidia-smi compute-apps failed: {err or proc.stdout}")
        return []
    rows: list[dict[str, str]] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 5:
            continue
        rows.append(
            {
                "gpu_uuid": parts[0],
                "gpu_bus_id": parts[1],
                "pid": parts[2],
                "process_name": parts[3],
                "used_gpu_memory": parts[4],
            }
        )
    cmdlines = _pid_cmdlines(context, [row["pid"] for row in rows if row.get("pid")])
    for row in rows:
        cmdline = cmdlines.get(row["pid"], "")
        if cmdline:
            row["cmdline"] = cmdline
        row["name"] = _display_name(row.get("process_name") or "", row.get("pid") or "", cmdline)
    return rows


def gpu_device_stats(
    context: str | None,
    *,
    gpus: str,
    cuda_image: str = "nvidia/cuda:12.8.1-base-ubuntu24.04",
) -> dict[str, Any]:
    proc = _run_nvidia_smi(
        context,
        gpus,
        [
            "--query-gpu=index,name,pci.bus_id,utilization.gpu,utilization.memory,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ],
        cuda_image=cuda_image,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return {}
    line = proc.stdout.splitlines()[0]
    parts = [part.strip() for part in line.split(",")]
    if len(parts) < 7:
        return {}
    return {
        "index": parts[0],
        "name": parts[1],
        "pci_bus_id": parts[2],
        "utilization_gpu": _parse_mib(parts[3]),
        "utilization_memory": _parse_mib(parts[4]),
        "memory_used_mib": _parse_mib(parts[5]),
        "memory_total_mib": _parse_mib(parts[6]),
    }


def gpu_occupancy(context: str | None, gpus: str) -> dict[str, Any]:
    """Snapshot of compute apps + device util. Never decides idle vs busy."""
    return {
        "compute_apps": gpu_compute_apps(context, gpus=gpus),
        "gpu": gpu_device_stats(context, gpus=gpus),
    }


# KFD lists every process holding /dev/kfd as /sys/class/kfd/kfd/proc/<host pid>
# (with per-GPU vram_<gpu_id> byte counts); amdgpu exposes busy % and VRAM on
# the render node. sysfs is the host's inside any container, so this works
# through a remote docker context like host_loadavg.
_AMD_PROBE = r"""
for p in /sys/class/kfd/kfd/proc/*; do
  [ -d "$p" ] || continue
  echo "PID ${p##*/} $(cat "$p"/vram_* 2>/dev/null | awk '{s+=$1} END {print s+0}')"
done
for d in /sys/class/drm/renderD*/device; do
  [ -r "$d/gpu_busy_percent" ] || continue
  echo "GPU ${d%/device} $(cat "$d/gpu_busy_percent") $(cat "$d/mem_info_vram_used") $(cat "$d/mem_info_vram_total")"
  break
done
"""


def amd_occupancy(context: str | None) -> dict[str, Any]:
    """KFD compute processes + amdgpu busy/VRAM, in gpu_occupancy's shape."""
    proc = _run([*docker_prefix(context), "run", "--rm", "alpine:3.20", "sh", "-c", _AMD_PROBE])
    if proc.returncode != 0:
        raise GuardError(f"amd occupancy probe failed: {proc.stderr.strip()}")
    apps: list[dict[str, str]] = []
    gpu: dict[str, Any] = {}
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[0] == "PID":
            mib = int(parts[2]) / (1024.0 * 1024.0)
            apps.append({"pid": parts[1], "process_name": "", "used_gpu_memory": f"{mib:.0f} MiB"})
        elif len(parts) == 5 and parts[0] == "GPU":
            gpu = {
                "name": Path(parts[1]).name,
                "utilization_gpu": float(parts[2]),
                "memory_used_mib": int(parts[3]) / (1024.0 * 1024.0),
                "memory_total_mib": int(parts[4]) / (1024.0 * 1024.0),
            }
    cmdlines = _pid_cmdlines(context, [app["pid"] for app in apps])
    for app in apps:
        cmdline = cmdlines.get(app["pid"], "")
        if cmdline:
            app["cmdline"] = cmdline
        app["name"] = _display_name("", app["pid"], cmdline)
    return {"compute_apps": apps, "gpu": gpu}


def device_occupancy(context: str | None, *, gpus: str | None, amd: bool = False) -> dict[str, Any]:
    if amd:
        return amd_occupancy(context)
    if gpus:
        return gpu_occupancy(context, gpus)
    return {}


def format_foreign_load(snapshot: Mapping[str, Any] | None) -> str:
    """PR/history note, e.g. ``parakeet 3.0 GiB, util 14%`` or ``none``."""
    if not snapshot:
        return "none"
    parts: list[str] = []
    for app in snapshot.get("compute_apps") or []:
        if not isinstance(app, Mapping):
            continue
        name = str(app.get("name") or _display_name(
            str(app.get("process_name") or ""),
            str(app.get("pid") or ""),
            str(app.get("cmdline") or ""),
        ))
        mib = _parse_mib(app.get("used_gpu_memory") or app.get("memory_used_mib"))
        parts.append(f"{name}{_format_mib(mib) if mib is not None else ''}".strip())
    gpu = snapshot.get("gpu") if isinstance(snapshot.get("gpu"), Mapping) else {}
    util = gpu.get("utilization_gpu") if isinstance(gpu, Mapping) else None
    if util is not None:
        parts.append(f"util {util:.0f}%")
    return ", ".join(parts) if parts else "none"


@dataclass
class LockHandle:
    """A held GPU lock: an open ``flock``-ed descriptor, or an ssh process holding one."""

    host: str | None
    path: str
    fd: int | None = None
    proc: subprocess.Popen[str] | None = None


def _acquire_lock_once(host: str | None, path: str) -> LockHandle:
    if not host:
        if fcntl is None:
            raise GuardError(f"could not acquire {path}: local locks need flock (POSIX only)")
        try:
            # O_RDONLY also opens a directory left by the old mkdir lock.
            fd = os.open(path, os.O_RDONLY | os.O_CREAT, 0o666)
        except IsADirectoryError:
            fd = os.open(path, os.O_RDONLY)
        except OSError as exc:
            raise GuardError(f"could not acquire {path}: {exc}") from exc
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(fd)
            raise GuardError(f"could not acquire {path}: already held") from exc
        return LockHandle(host=None, path=path, fd=fd)
    quoted = shlex.quote(path)
    proc = subprocess.Popen(
        ["ssh", "-o", "BatchMode=yes", host, f"flock -n {quoted} sh -c 'echo LOCKED; exec cat'"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    if proc.stdout.readline().strip() == "LOCKED":
        return LockHandle(host=host, path=path, proc=proc)
    proc.kill()
    _, err = proc.communicate()
    raise GuardError(f"could not acquire {host}:{path}: {(err or '').strip() or 'already held'}")


def acquire_lock(
    host: str | None,
    path: str,
    *,
    retries: int = 0,
    retry_s: float = DEFAULT_RETRY_S,
) -> LockHandle:
    """Take an exclusive ``flock`` on ``path``. Local when ``host`` is empty; else over ssh.

    CI jobs run on the GPU host itself (``--docker-context default``) and
    lock the target's ``/tmp/gpu-lock-<host>-N`` locally, so they interlock
    with anyone holding it by hand (docs/ci-toolchain.md#gpu-hosts). The kernel
    drops the lock when the holder exits, so a cancelled job cannot leave
    it held. Retry when the lock is held; do not steal it.
    """
    last: GuardError | None = None
    for attempt in range(retries + 1):
        try:
            return _acquire_lock_once(host, path)
        except GuardError as exc:
            last = exc
            if attempt < retries:
                time.sleep(retry_s)
    assert last is not None
    raise last


def release_lock(handle: LockHandle | None) -> None:
    if handle is None:
        return
    if handle.fd is not None:
        try:
            fcntl.flock(handle.fd, fcntl.LOCK_UN)
        finally:
            os.close(handle.fd)
    if handle.proc is not None:
        try:
            if handle.proc.stdin:
                handle.proc.stdin.close()
            handle.proc.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            handle.proc.kill()


def wait_for_idle(
    *,
    context: str | None,
    gpus: str | None,
    load_fraction: float = DEFAULT_LOAD_FRACTION,
    retries: int = DEFAULT_RETRIES,
    retry_s: float = DEFAULT_RETRY_S,
    shared_device: bool = False,
    amd: bool = False,
) -> dict[str, Any]:
    """Return a snapshot of load (and GPU occupancy; ``amd`` reads KFD instead of NVML).

    Exclusive GPUs (``shared_device=False``) raise ``GuardError`` if compute
    apps stay present. Shared GPUs (targets with ``shared_device``) record foreign processes
    and return immediately — they never refuse or skip because of them. Host
    loadavg is ignored for GPU jobs: GPU hosts run other CPU work (docs/benchmarks.md#hosts).
    """
    last: dict[str, Any] = {}
    nproc = host_nproc(context)
    attempts = 1 if shared_device else retries + 1
    for attempt in range(attempts):
        load = host_loadavg(context)
        snapshot: dict[str, Any] = {
            "nproc": nproc,
            "loadavg": list(load),
            "load_fraction": load[0] / float(nproc),
            "attempt": attempt,
            "shared_device": shared_device,
        }
        busy_cpu = False
        if not gpus and not amd:
            busy_cpu = snapshot["load_fraction"] > load_fraction
        busy_gpu = False
        if gpus or amd:
            snapshot.update(device_occupancy(context, gpus=gpus, amd=amd))
            snapshot["foreign_load"] = format_foreign_load(snapshot)
            # NVML reports containerized processes as process_name "[Not Found]".
            # Those are live occupants (co-tenants: docs/ci-toolchain.md#gpu-hosts).
            busy_gpu = bool(snapshot.get("compute_apps")) and not shared_device
        last = snapshot
        if shared_device or (not busy_cpu and not busy_gpu):
            snapshot["idle"] = not busy_cpu and not bool(snapshot.get("compute_apps"))
            return snapshot
        if attempt < attempts - 1:
            time.sleep(retry_s)
    last["idle"] = False
    raise GuardError(f"host not idle after {retries} retries: {last}")


def require_device(snapshot: Mapping[str, Any], expected: str | None) -> None:
    """Raise ``GuardError`` unless the NVIDIA GPU ``snapshot`` read is ``expected`` (a target's ``device``).

    ``docker --gpus device=N`` names an nvidia-smi index, and indices move when a host's GPUs change: a target pinned
    to one would run on, and label its results with, whatever GPU took that index. A snapshot without a GPU name
    (nvidia-smi failed) is not checked. AMD snapshots name a render node, so callers check NVIDIA targets only.
    """
    name = (snapshot.get("gpu") or {}).get("name")
    if expected and name and name != expected:
        raise GuardError(
            f"--gpus selects {name!r}, not the target's {expected!r}: "
            "update docs/ci-toolchain.md#gpu-hosts and the files it names"
        )


def snapshot_load(context: str | None, gpus: str | None = None, *, amd: bool = False) -> dict[str, Any]:
    nproc = host_nproc(context)
    load = host_loadavg(context)
    snapshot: dict[str, Any] = {
        "nproc": nproc,
        "loadavg": list(load),
        "load_fraction": load[0] / float(nproc),
    }
    if gpus or amd:
        snapshot.update(device_occupancy(context, gpus=gpus, amd=amd))
        snapshot["foreign_load"] = format_foreign_load(snapshot)
    return snapshot
