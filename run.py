"""Single entry point for the numerical companion. See README.md for the study design."""

import argparse
import hashlib
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def integrity():
    seen = set()
    for line in (ROOT / "SHA256SUMS.txt").read_text(encoding="utf8").splitlines():
        digest, relative = line.split("  ", 1)
        file = (ROOT / relative).resolve()
        assert file.is_relative_to(ROOT) and relative not in seen
        with file.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                raise ValueError(f"Changed file: {relative}")
        seen.add(relative)
    assert "run.py" in seen and "results/data/bayes_trial_errors.npz" in seen
    print(f"Verified {len(seen)} archived file hashes.")


def main():
    if not __debug__:
        raise RuntimeError("Use Python without -O or PYTHONOPTIMIZE.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", nargs="?", default="verify", choices=("verify", "integrity", "assets", "full")
    )
    parser.add_argument("--jobs", type=int, default=4, choices=range(1, 17))
    parser.add_argument("--paper", type=Path, help="Path to an extracted Overleaf package")
    parser.add_argument("--out", type=Path, help="Fresh output directory for assets or full")
    parser.add_argument(
        "--v26-data", type=Path, help="Optional original TVT CSV directory for comparison"
    )
    args = parser.parse_args()
    for key in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "1"
    saved = ROOT / "results"
    if args.mode in ("verify", "integrity"):
        if args.out:
            parser.error("Only assets and full accept --out")
        integrity()
        if args.mode == "integrity":
            return
        folder = saved
    else:
        folder = (
            args.out
            or ROOT / "build" / (args.mode + "-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
        ).resolve()
        if folder == saved or saved in folder.parents:
            parser.error("Choose a new location outside the archived results.")
        folder.mkdir(parents=True, exist_ok=False)
        print(f"Output directory {folder}", flush=True)
    os.environ["RSS_RESULTS"] = str(folder)
    from runner import launch, parallel, prepare, simulations
    from scripts.claims import check
    from scripts.compare import reference, verify_paper

    if args.mode == "full":
        simulations(args.jobs)
        launch("collect", "-m scripts.collect")
    if args.mode == "assets":
        # Stage only the numerical inputs. Avoid mutating any released artifact.
        for name in (
            "cells",
            "data",
            "radial_design",
            "bayesian",
            "energy",
            "identifiability",
            "multi_device",
        ):
            shutil.copytree(saved / name, folder / name)
        prepare()
    if args.mode in ("assets", "full"):
        tasks = [
            [("tables", "-m scripts.make_tables")],
            [("tikz", "-m figures.generate")],
            [("figures", "-m scripts.make_figures")],
            [("panels", "-m scripts.panels")],
        ]
        if args.mode == "full":
            tasks.append([("replay", f"-m analysis.replay --full --jobs {min(8, args.jobs)}")])
        parallel(tasks, args.jobs)
    else:
        from analysis.replay import audit, core

        core()
        audit()
    store = args.mode != "verify"
    if args.v26_data:
        reference(args.v26_data, write=store)
    verify_paper(args.paper, write=store)
    check(folder if store else None)
    print("PASS", flush=True)


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    main()
