"""Command line: python -m arable_land <grid|acquire|classify|mosaic|sieve|vectorize|finalize|run> --config <yaml>."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from arable_land.config import load_config

PROCESSING_STEPS = ("classify", "mosaic", "sieve", "vectorize", "finalize")
COMMANDS = ("grid", "acquire", *PROCESSING_STEPS, "run")


def _step_module(name: str):
    import importlib
    return importlib.import_module(f"arable_land.{name}")


def run_processing(cfg: dict, steps: tuple[str, ...]) -> Path:
    """Run processing steps in order inside ONE run folder, decided once before the first step."""
    from arable_land.layout import resolve_run
    run_dir = resolve_run(cfg, start_new_allowed=steps[0] == "classify")
    logging.getLogger(__name__).info("run folder: %s", run_dir)
    for name in steps:
        _step_module(name).run(cfg, run_dir)
    return run_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="arable_land", description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    if args.command == "grid":
        from arable_land.grid import build_grid
        build_grid(cfg)
    elif args.command == "acquire":
        from arable_land.acquire import run as acquire
        acquire(cfg)
    elif args.command == "run":
        from arable_land.grid import build_grid
        from arable_land.acquire import run as acquire
        if cfg["inputs"]["source"] == "stack":
            build_grid(cfg)
            acquire(cfg)
        run_processing(cfg, PROCESSING_STEPS)
    else:
        run_processing(cfg, (args.command,))
