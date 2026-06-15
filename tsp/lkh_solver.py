"""
lkh_solver.py
=============
Thin wrapper around the LKH-3 solver binary for solving `TSPInstance`
objects produced by `generator.py`.

LKH (https://github.com/blaulan/LKH-3 mirror of Helsgaun's LKH-3) is a
state-of-the-art heuristic TSP solver and is used here as the "ground
truth" / benchmark against which any ML approach will be compared.

This module:
  1. Writes a TSPInstance out as a TSPLIB `.tsp` file (EXPLICIT distance
     matrix, so it works for both planar and geo instances uniformly).
  2. Writes an LKH `.par` parameter file.
  3. Runs the LKH binary as a subprocess.
  4. Parses the resulting `.tour` file back into a numpy array, and
     reports the tour length / runtime.

Everything happens in a temporary directory by default so repeated
calls don't clutter the filesystem; pass `workdir` if you want to keep
the generated files around for inspection.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .generator import TSPInstance


# --------------------------------------------------------------------------- #
# Locate the LKH binary
# --------------------------------------------------------------------------- #

# Allow override via environment variable; otherwise look for a binary
# named "LKH" next to this package, or on PATH.
def _default_lkh_path() -> str:
    env = os.environ.get("LKH_PATH")
    if env:
        return env

    here = Path(__file__).resolve().parent.parent  # tsp_project/
    candidate = here / "LKH"
    if candidate.exists():
        return str(candidate)

    return "LKH"  # fall back to PATH lookup


LKH_PATH = _default_lkh_path()


# --------------------------------------------------------------------------- #
# Result container
# --------------------------------------------------------------------------- #

@dataclass
class LKHResult:
    tour: np.ndarray          # visiting order, shape (n,), 0-indexed
    tour_length: float         # computed using the instance's own dist matrix
    lkh_reported_length: Optional[float]  # length as reported in LKH's output
    runtime_s: float
    raw_stdout: str


# --------------------------------------------------------------------------- #
# TSPLIB file writers
# --------------------------------------------------------------------------- #

def _write_tsplib_explicit(inst: TSPInstance, path: Path, scale: float = 1000.0) -> None:
    """Write `inst` as a TSPLIB file with an EXPLICIT distance matrix.

    LKH works with integer distances. We scale + round the (possibly
    float, possibly Haversine-km) distance matrix to integers, which is
    standard practice for TSPLIB instances.

    Parameters
    ----------
    scale : float
        Multiplier applied before rounding to integers. Larger values
        preserve more precision at the cost of larger numbers. 1000 is
        a sane default for both unit-square and km-scale instances.
    """
    n = inst.n
    d = np.rint(inst.dist_matrix * scale).astype(np.int64)
    # TSPLIB EXPLICIT matrices are conventionally symmetric & 0 diagonal
    np.fill_diagonal(d, 0)

    lines = []
    lines.append(f"NAME: {inst.name}")
    lines.append("TYPE: TSP")
    lines.append(f"DIMENSION: {n}")
    lines.append("EDGE_WEIGHT_TYPE: EXPLICIT")
    lines.append("EDGE_WEIGHT_FORMAT: FULL_MATRIX")
    lines.append("EDGE_WEIGHT_SECTION")
    for i in range(n):
        lines.append(" ".join(str(x) for x in d[i]))
    lines.append("EOF")

    path.write_text("\n".join(lines))


def _write_par_file(
    par_path: Path,
    tsp_path: Path,
    tour_path: Path,
    runs: int = 1,
    max_trials: Optional[int] = None,
    seed: Optional[int] = None,
    time_limit: Optional[float] = None,
    extra_params: Optional[dict] = None,
) -> None:
    """Write an LKH parameter (.par) file.

    Parameters
    ----------
    runs : int
        Number of independent LKH runs (LKH keeps the best). 1 is fine
        for quick benchmarking; increase for closer-to-optimal results.
    max_trials : int, optional
        Max number of trials per run. Defaults to instance dimension if
        not given (LKH default behaviour).
    seed : int, optional
        RNG seed for LKH itself (for reproducibility).
    time_limit : float, optional
        Wall-clock time limit in seconds (TOTAL_TIME_LIMIT).
    extra_params : dict, optional
        Any additional raw "KEY = VALUE" parameters to pass through,
        e.g. {"POPULATION_SIZE": 10, "MAX_CANDIDATES": 8}. This is the
        main hook for future experimentation (different LKH settings,
        candidate-list overrides, etc).
    """
    params = {
        "PROBLEM_FILE": str(tsp_path),
        "OUTPUT_TOUR_FILE": str(tour_path),
        "RUNS": runs,
        "TRACE_LEVEL": 0,
    }
    if max_trials is not None:
        params["MAX_TRIALS"] = max_trials
    if seed is not None:
        params["SEED"] = seed
    if time_limit is not None:
        params["TIME_LIMIT"] = time_limit
    if extra_params:
        params.update(extra_params)

    lines = [f"{k} = {v}" for k, v in params.items()]
    par_path.write_text("\n".join(lines))


# --------------------------------------------------------------------------- #
# Tour file parser
# --------------------------------------------------------------------------- #

def _parse_tour_file(tour_path: Path, n: int) -> np.ndarray:
    """Parse an LKH/TSPLIB .tour file into a 0-indexed visiting order."""
    tour = []
    in_section = False
    for line in tour_path.read_text().splitlines():
        line = line.strip()
        if line == "TOUR_SECTION":
            in_section = True
            continue
        if not in_section:
            continue
        if line in ("-1", "EOF"):
            break
        tour.append(int(line) - 1)  # TSPLIB is 1-indexed

    tour = np.array(tour, dtype=int)
    assert len(tour) == n, f"Expected {n} nodes in tour, got {len(tour)}"
    return tour


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #

def solve_with_lkh(
    inst: TSPInstance,
    runs: int = 1,
    max_trials: Optional[int] = None,
    seed: Optional[int] = 1,
    time_limit: Optional[float] = None,
    scale: float = 1000.0,
    extra_params: Optional[dict] = None,
    workdir: Optional[str] = None,
    lkh_path: Optional[str] = None,
) -> LKHResult:
    """Solve `inst` using the LKH-3 binary and return an `LKHResult`.

    Parameters
    ----------
    inst : TSPInstance
    runs : int
        Number of LKH runs (best kept). See `_write_par_file`.
    max_trials : int, optional
        Trials per run. If None, LKH defaults to `inst.n`.
    seed : int, optional
        RNG seed passed to LKH for reproducibility.
    time_limit : float, optional
        Optional wall-clock time limit (seconds) - useful once instance
        sizes get large.
    scale : float
        Scaling factor applied before converting distances to the
        integers LKH expects (see `_write_tsplib_explicit`).
    extra_params : dict, optional
        Extra raw LKH parameters, passed straight through.
    workdir : str, optional
        Directory to write temp files into. If None, a temporary
        directory is created and cleaned up automatically.
    lkh_path : str, optional
        Path to the LKH binary. Defaults to `LKH_PATH` (auto-detected).

    Returns
    -------
    LKHResult
    """
    lkh_path = lkh_path or LKH_PATH

    def _run(tmpdir: str) -> LKHResult:
        tmp = Path(tmpdir)
        tsp_path = tmp / f"{inst.name}.tsp"
        tour_path = tmp / f"{inst.name}.tour"
        par_path = tmp / f"{inst.name}.par"

        _write_tsplib_explicit(inst, tsp_path, scale=scale)
        _write_par_file(
            par_path, tsp_path, tour_path,
            runs=runs, max_trials=max_trials, seed=seed,
            time_limit=time_limit, extra_params=extra_params,
        )

        start = time.time()
        proc = subprocess.run(
            [lkh_path, str(par_path)],
            capture_output=True, text=True, cwd=tmpdir,
        )
        runtime_s = time.time() - start

        if proc.returncode != 0:
            raise RuntimeError(
                f"LKH failed (exit {proc.returncode}).\n"
                f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
            )

        tour = _parse_tour_file(tour_path, inst.n)
        tour_length = inst.tour_length(tour)

        lkh_reported = _extract_reported_length(proc.stdout)

        return LKHResult(
            tour=tour,
            tour_length=tour_length,
            lkh_reported_length=lkh_reported,
            runtime_s=runtime_s,
            raw_stdout=proc.stdout,
        )

    if workdir is not None:
        os.makedirs(workdir, exist_ok=True)
        return _run(workdir)
    else:
        with tempfile.TemporaryDirectory() as tmpdir:
            return _run(tmpdir)


def _extract_reported_length(stdout: str) -> Optional[float]:
    """Best-effort extraction of the final cost LKH reports in stdout."""
    best = None
    for line in stdout.splitlines():
        line = line.strip()
        if line.startswith("Cost.min"):
            # Typical line: "Cost.min = 12345, ..."
            try:
                part = line.split("=")[1].split(",")[0].strip()
                best = float(part)
            except (IndexError, ValueError):
                pass
    return best


# --------------------------------------------------------------------------- #
# Quick self-test
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    from .generator import random_uniform_instance

    inst = random_uniform_instance(n=50, seed=0, name="selftest_n50")
    result = solve_with_lkh(inst, runs=1, seed=1, time_limit=10)

    print("Tour:", result.tour)
    print(f"Tour length (recomputed): {result.tour_length:.2f}")
    print(f"LKH reported length:      {result.lkh_reported_length}")
    print(f"Runtime: {result.runtime_s:.3f}s")
