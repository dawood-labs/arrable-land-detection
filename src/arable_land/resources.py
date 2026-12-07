"""Machine resources at runtime: usable CPUs and memory (container aware), worker counts.

Containers report the host's cores and RAM through ``os.cpu_count()`` and ``/proc/meminfo``; the real limits
are in the cgroup files (own cgroup and every ancestor). The tightest limit wins. Page cache that the kernel
can drop (``inactive_file``) is not counted as used. Config section ``resources`` (each value ``auto`` or int):
``cpus``, ``io_threads``, ``cpu_workers``; ``memory_fraction`` = share of available memory a step may plan for.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

_SYS_ROOT = Path("/")          # tests may point this at a fake tree
_UNLIMITED = 1 << 60           # cgroup v1 "no limit"
GB = 1024**3


@dataclass(frozen=True)
class Resources:
    cpus: int
    memory_total_bytes: int
    memory_available_bytes: int

    def describe(self) -> str:
        return (f"{self.cpus} CPUs, {self.memory_available_bytes / GB:.1f} GB available "
                f"of {self.memory_total_bytes / GB:.1f} GB")


def _read(path: str) -> str | None:
    try:
        return (_SYS_ROOT / path.lstrip("/")).read_text().strip()
    except OSError:
        return None


def _int_setting(value) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _cgroup_dirs() -> list[str]:
    """cgroup v2 directories of this process, own level first, root last."""
    rel = "/"
    for line in (_read("/proc/self/cgroup") or "").splitlines():
        if line.startswith("0::"):
            rel = line[3:]
    parts = [p for p in rel.strip("/").split("/") if p]
    return ["/".join(["/sys/fs/cgroup", *parts[:i]]) for i in range(len(parts), -1, -1)]


def _cpu_quota() -> float | None:
    limits = []
    for d in _cgroup_dirs():
        quota, _, period = (_read(f"{d}/cpu.max") or "max").partition(" ")
        if quota != "max" and period:
            limits.append(int(quota) / int(period))
    q, p = _read("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"), _read("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    if q and p and int(q) > 0:
        limits.append(int(q) / int(p))
    return min(limits) if limits else None


def _cgroup_memory() -> tuple[int | None, int | None]:
    """(tightest limit, smallest free headroom) over the cgroup chain; (None, None) without limits."""
    levels = []
    for d in _cgroup_dirs():
        limit = _read(f"{d}/memory.max")
        if limit and limit != "max":
            used = int(_read(f"{d}/memory.current") or 0)
            for line in (_read(f"{d}/memory.stat") or "").splitlines():
                key, _, val = line.partition(" ")
                if key == "inactive_file":
                    used -= int(val)
            levels.append((int(limit), max(0, used)))
    limit_v1 = _read("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    if limit_v1 and int(limit_v1) < _UNLIMITED:
        levels.append((int(limit_v1), int(_read("/sys/fs/cgroup/memory/memory.usage_in_bytes") or 0)))
    if not levels:
        return None, None
    return min(lim for lim, _ in levels), min(max(0, lim - used) for lim, used in levels)


def _host_memory() -> tuple[int, int]:
    vals = {}
    for line in (_read("/proc/meminfo") or "").splitlines():
        key, _, rest = line.partition(":")
        if rest.split():
            vals[key] = int(rest.split()[0]) * 1024
    total = vals.get("MemTotal", 4 * GB)
    return total, vals.get("MemAvailable", total)


def _guaranteed_memory() -> int | None:
    """JupyterHub's guaranteed request (MEM_GUARANTEE, bytes): going above it risks eviction."""
    val = os.environ.get("MEM_GUARANTEE", "")
    return int(float(val)) if val.replace(".", "", 1).isdigit() else None


def detect_resources(cfg: dict | None = None) -> Resources:
    """Usable CPUs (affinity, cgroup quota, config cap) and memory (host, cgroup, guaranteed request)."""
    rcfg = (cfg or {}).get("resources") or {}
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    quota = _cpu_quota()
    if quota is not None:
        cpus = min(cpus, max(1, int(quota)))
    cap = _int_setting(rcfg.get("cpus"))
    if cap is not None:
        cpus = max(1, min(cpus, cap))
    total, avail = _host_memory()
    cg_limit, cg_free = _cgroup_memory()
    if cg_limit is not None:
        total, avail = min(total, cg_limit), min(avail, cg_free)
    guarantee = _guaranteed_memory()
    if guarantee is not None:
        total, avail = min(total, guarantee), min(avail, guarantee)
    return Resources(cpus=cpus, memory_total_bytes=int(total), memory_available_bytes=int(avail))


def memory_budget_bytes(res: Resources, cfg: dict | None = None) -> int:
    frac = float(((cfg or {}).get("resources") or {}).get("memory_fraction", 0.6))
    return max(64 * 1024**2, int(res.memory_available_bytes * frac))


def io_threads(res: Resources, cfg: dict | None = None, cap: int = 32) -> int:
    """Threads for network-bound work (more than CPUs is fine: they mostly wait)."""
    val = _int_setting(((cfg or {}).get("resources") or {}).get("io_threads"))
    return max(1, val) if val is not None else max(2, min(cap, res.cpus * 4))


def cpu_workers(res: Resources, cfg: dict | None = None, mem_per_worker_bytes: int | None = None) -> int:
    """Processes for CPU-bound work: one CPU left free, and the sum of worker memory within the budget."""
    val = _int_setting(((cfg or {}).get("resources") or {}).get("cpu_workers"))
    n = val if val is not None else (res.cpus - 1 if res.cpus > 2 else res.cpus)
    if mem_per_worker_bytes:
        n = min(n, memory_budget_bytes(res, cfg) // mem_per_worker_bytes)
    return max(1, int(n))
