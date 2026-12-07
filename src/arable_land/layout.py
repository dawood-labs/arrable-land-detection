"""Run folders, atomic writes, resumable steps and per-step metrics (shared by every processing step)."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Callable, Iterable

import psutil

from arable_land.config import job_dir
from arable_land.resources import detect_resources

log = logging.getLogger(__name__)

_RUN_RE = re.compile(r"^run_(\d+)$")


def latest_run_number(job: Path) -> int:
    """Highest ``run_<N>`` under ``job``; 0 when there is none."""
    if not job.exists():
        return 0
    nums = [int(m.group(1)) for p in job.iterdir() if (m := _RUN_RE.match(p.name)) and p.is_dir()]
    return max(nums, default=0)


def resolve_run(cfg: dict, start_new_allowed: bool = True) -> Path:
    """The run folder for this command, decided once.

    ``new`` -> highest N + 1 (only where a command may start a run), ``resume_latest`` -> highest N (or 1).
    A step that consumes earlier output (``start_new_allowed=False``) always uses the highest existing run.
    """
    job = job_dir(cfg)
    strategy = cfg["run"]["strategy"]
    if strategy not in ("new", "resume_latest"):
        raise ValueError(f"run.strategy must be 'new' or 'resume_latest', got {strategy!r}")
    last = latest_run_number(job)
    if start_new_allowed and strategy == "new":
        number = last + 1
    elif last == 0 and start_new_allowed:
        number = 1
    elif last == 0:
        raise FileNotFoundError(f"no run folder under {job}; run the earlier steps first")
    else:
        number = last
    run_dir = job / f"run_{number}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def atomic_path(final: Path) -> Path:
    """Temporary sibling to write to; ``os.replace`` it onto ``final`` when complete."""
    return final.with_name(f".{final.stem}.tmp{final.suffix}")


def commit(tmp: Path, final: Path) -> None:
    os.replace(tmp, final)


def write_gpkg(gdf, final: Path) -> None:
    """Write a GeoPackage atomically; the layer is named after the final file."""
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = atomic_path(final)
    gdf.to_file(tmp, driver="GPKG", engine="pyogrio", layer=final.stem)
    commit(tmp, final)


def stats_signature(paths: Iterable[Path]) -> list[list]:
    """(name, size, mtime_ns) per existing path: detects changed inputs without reading them."""
    out = []
    for p in sorted(Path(x) for x in paths):
        st = p.stat() if p.exists() else None
        out.append([p.name, st.st_size if st else -1, st.st_mtime_ns if st else -1])
    return out


def params_hash(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def dir_bytes(paths: Iterable[Path]) -> int:
    total = 0
    for p in paths:
        p = Path(p)
        if p.is_dir():
            total += sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
        elif p.exists():
            total += p.stat().st_size
    return total


class PeakMemory:
    """Samples the summed RSS of this process and all its children; keeps the maximum."""

    def __init__(self, interval: float = 0.2):
        self.interval, self.peak, self._stop = interval, 0, threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _sample(self) -> None:
        me = psutil.Process()
        total = 0
        for proc in [me, *me.children(recursive=True)]:
            try:
                total += proc.memory_info().rss
            except psutil.NoSuchProcess:
                continue
        self.peak = max(self.peak, total)

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.interval)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self._sample()


def metrics_path(run_dir: Path, name: str) -> Path:
    return run_dir / "logs" / f"{name}_metrics.json"


def run_step(run_dir: Path, name: str, *, inputs: list[Path], outputs: list[Path], params: dict,
             fn: Callable[[], dict | None]) -> dict:
    """Run ``fn`` unless every output exists and inputs + parameters are unchanged since the last run.

    ``fn`` writes the outputs atomically and may return extra metrics. Returns the metrics dict
    (wall time, peak memory incl. worker processes, output size, parameters) that is also saved as JSON.
    """
    mpath = metrics_path(run_dir, name)
    signature = {"inputs": stats_signature(inputs), "params": params_hash(params)}
    if mpath.exists() and all(Path(o).exists() for o in outputs):
        previous = json.loads(mpath.read_text())
        if previous.get("signature") == signature:
            log.info("step %s: outputs exist and inputs are unchanged, skipping", name)
            previous["skipped"] = True
            return previous
    t0 = time.perf_counter()
    with PeakMemory() as mem:
        extra = fn() or {}
    metrics = {
        "step": name,
        "wall_time_s": round(time.perf_counter() - t0, 2),
        "peak_memory_gb": round(mem.peak / 1024**3, 3),
        "output_bytes": dir_bytes(outputs),
        "cpus": detect_resources().cpus,
        "parameters": params,
        "signature": signature,
        **extra,
    }
    mpath.parent.mkdir(parents=True, exist_ok=True)
    tmp = atomic_path(mpath)
    tmp.write_text(json.dumps(metrics, indent=2, default=str))
    commit(tmp, mpath)
    log.info("step %s: %.1f s, peak %.2f GB", name, metrics["wall_time_s"], metrics["peak_memory_gb"])
    return metrics


def run_paths(cfg: dict, run_dir: Path) -> dict[str, Path]:
    """Every step input/output location of one run."""
    name = str(cfg["aoi"]["name"])
    return {
        "classified": run_dir / "classified",
        "mosaic_raw": run_dir / "mosaic" / f"{name}_arable_mosaic_raw.tif",
        "mosaic_smoothed": run_dir / "mosaic" / f"{name}_arable_mosaic_smoothed.tif",
        "vector_raw": run_dir / "vector" / f"{name}_arable_classification_raw.gpkg",
        "final": run_dir / "final" / f"{name}_arable_classification_final.gpkg",
        "aoi_reference": run_dir / "final" / "aoi_boundary_reference.gpkg",
    }
