"""Reproduce the computations in independent processes with fixed BLAS threading."""

import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = Path(os.environ.get("RSS_RESULTS", ROOT / "results")).resolve()


def prepare():
    for name in [
        "logs",
        "data",
        "cells",
        "bayesian",
        "energy",
        "radial_design",
        "identifiability",
        "field",
        "multi_device",
        "figures",
        "tables",
    ]:
        (OUT / name).mkdir(parents=True, exist_ok=True)


def launch(key, cmd):
    wd = ROOT
    env = dict(
        os.environ,
        RSS_RESULTS=str(OUT),
        PYTHONUTF8="1",
        PYTHONHASHSEED="0",
        PYTHONDONTWRITEBYTECODE="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )
    env.pop("PYTHONOPTIMIZE", None)
    args = cmd.split()
    stamp = time.perf_counter()
    print(f"Starting {key}", flush=True)
    with (OUT / "logs" / f"{key}.log").open("w", encoding="utf8", newline="\n") as log:
        log.write(f"python -B -u {cmd}\n")
        log.flush()
        job = subprocess.Popen(
            [sys.executable, "-B", "-u", *args],
            cwd=wd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf8",
            errors="replace",
        )
        for line in job.stdout:
            log.write(line.replace(str(ROOT), "<code>").replace(str(OUT), "<results>"))
            log.flush()
        code = job.wait()
        elapsed = time.perf_counter() - stamp
        log.write(f"Exit {code}. Elapsed {elapsed:.2f} s.\n")
    if code:
        raise RuntimeError(f"Check logs/{key}.log (exit {code})")
    print(f"Passed {key} in {elapsed:.1f} s", flush=True)


def chain(*tasks):
    for step in tasks:
        launch(*step)


def parallel(tasks, workers):
    errors = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        todo = [pool.submit(chain, *g) for g in tasks]
        for job in as_completed(todo):
            try:
                job.result()
            except Exception as ex:
                errors.append(str(ex))
                print(str(ex), flush=True)
    if errors:
        raise RuntimeError("\n".join(errors))


def simulations(workers):
    prepare()
    launch("certificate", "-m analysis.exact")
    launch("geometry", "-m experiments.radial_design.study")
    tasks = [
        [
            ("energy", "-m experiments.energy_tradeoff.energy"),
            ("limits", "-m experiments.energy_tradeoff.budget"),
        ],
        [("design", "-m experiments.bayesian.bayes"), ("price", "-m experiments.bayesian.price")],
        [
            ("multi", "-m experiments.multi_device.mission"),
            ("multi_check", "-m experiments.multi_device.summarize"),
        ],
        [("cap", "-m experiments.energy_tradeoff.ring_cap --write")],
        [
            ("paired", "-m experiments.radial_design.paired"),
            ("inversion", "-m experiments.radial_design.ambiguity"),
            ("selection", "-m analysis.selection"),
        ],
        [
            ("slope", "-m experiments.identifiability.slope"),
            ("near", "-m experiments.identifiability.near"),
            ("irregular", "-m experiments.identifiability.irregular"),
        ],
        [("pilot", "-m experiments.radial_design.pilot")],
        [("calibration", "-m experiments.calibration")],
        [("split", "-m analysis.biexp_split")],
        [("acceleration", "-m analysis.accel_energy")],
    ]
    # Launch the largest cell partitions early. Each nested list is one dependency chain.
    coverage = [
        [(tag, f"-m analysis.kappa_cells {tag}")] for tag in ("R6", "R4", "R5", "R3", "R1", "R2")
    ]
    mixture = [[("mixture", "-m analysis.biexp_cells")]]
    parallel(coverage[:3] + tasks[:1] + mixture + tasks[1:4] + coverage[3:] + tasks[4:], workers)
