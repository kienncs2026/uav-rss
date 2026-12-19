"""Compare a clean rerun with the external TVT reference and the actual Overleaf files."""

import csv
import hashlib
import json
import math
import re

import numpy as np
from src.channel.model import save_csv
from src.paths import DATA, PAPER, RESULTS


# Only display filenames changed between the received packet and this package.
def mapped(name):
    return (
        name.replace("v23_bayes_", "bayes_")
        .replace("table3_known", "table4_known")
        .replace("table2_all", "table3_all")
        .replace("table2_unknown", "table3_unknown")
    )


def rows(file):
    with file.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def differences(ref, actual):
    old = rows(ref)
    new = rows(actual)
    if ref.name == "table1_rational_replay.csv":
        # Retired coarse partitions for R4 and R6 are not in the publication.
        old = [r for r in old if r["partition"] == "refined" or r["row"] not in ("R4", "R6")]
        old.sort(key=lambda r: r["row"])
        new.sort(key=lambda r: r["row"])
    assert len(old) == len(new) > 0 and set(old[0]) == set(new[0]), (ref.name, len(old), len(new))
    issues, absolute, count = [], 0.0, 0
    for n, (a, b) in enumerate(zip(old, new, strict=True), 1):
        for key, value in a.items():
            count += 1
            if value == b[key]:
                continue
            try:
                x = float(value)
                y = float(b[key])
            except ValueError:
                issues.append((n, key, value, b[key]))
                continue
            absolute = max(absolute, abs(x - y))
            # Smooth floating point minimizers can vary in the last digits,
            # even when their objective values agree to machine precision.
            tol = 1e-9
            if key in (
                "r_opt_over_H",
                "r_single_opt",
                "F_over_eta",
                "r1",
                "r2",
                "best_r1",
                "best_r2",
                "relaxed_single_radius_over_H",
            ):
                tol = 1e-7
            if key == "rel_err" and ref.name == "biexp_split.csv" and 0 < x < 1e-6:
                # Tiny-h fitted errors depend on cancellation in the received integrand.
                # Use the published two significant figures for these errors only.
                if f"{x:.1e}" == f"{y:.1e}":
                    continue
            if not math.isclose(x, y, abs_tol=tol, rel_tol=tol):
                issues.append((n, key, x, y))
    return len(old), count, absolute, issues


def reference(folder, write=True):
    summary = []
    for saved in sorted(folder.glob("*.csv")):
        now = PAPER / mapped(saved.name)
        n, fields, worst, issues = differences(saved, now)
        summary.append(
            dict(
                reference=saved.name,
                rerun=now.name,
                rows=n,
                fields=fields,
                max_abs_error=worst,
                failures=len(issues),
            )
        )
        if issues:
            print(saved.name, len(issues), issues[:2])
    assert len(summary) == 37
    arr = folder / "v23_bayes_trial_errors.npz"
    with (
        np.load(arr, allow_pickle=False) as a,
        np.load(PAPER / mapped(arr.name), allow_pickle=False) as b,
    ):
        assert set(a.files) == set(b.files) == {"sigma1", "sigma2", "sigma4", "sigma8"}
        for key in sorted(a.files):
            x, y = a[key], b[key]
            assert x.shape == y.shape == (4096, 6)
            summary.append(
                dict(
                    reference=arr.name + " " + key,
                    rerun=mapped(arr.name),
                    rows=len(x),
                    fields=x.size,
                    max_abs_error=float(np.max(abs(x - y))),
                    failures=int(np.count_nonzero(~np.isclose(x, y, atol=1e-9, rtol=1e-10))),
                )
            )
    if write:
        save_csv(RESULTS / "reference_check.csv", summary)
    assert not any(z["failures"] for z in summary)
    print("All 37 data tables and 4 paired error matrices match at the documented precision.")


def blocks(folder):
    expected = {}
    for stem, prefix, total in [("main", "", 5), ("supplementary", "S", 7)]:
        source = (folder / (stem + ".tex")).read_text(encoding="utf-8-sig")
        tables = re.findall(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", source, re.S)
        assert len(tables) == total
        for i, table in enumerate(tables, 1):
            data = table.split(r"\midrule", 1)[1].split(r"\bottomrule")[0].strip()
            expected[f"table{prefix}{i}_rows.tex"] = data
        panels = re.findall(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", source, re.S)
        for i, text in enumerate(panels, 2 if prefix else 1):
            expected[f"fig0{i}.tex"] = text
    assert len(expected) == 15
    return expected


def verify_paper(folder=None, write=False):
    if folder:
        for name, digest in json.loads((DATA / "panel_hashes.json").read_text()).items():
            assert hashlib.sha256((folder / "figures" / name).read_bytes()).hexdigest() == digest, (
                name
            )
    expected = (
        json.loads((DATA / "paper_blocks.json").read_text(encoding="utf-8"))
        if folder is None
        else blocks(folder)
    )
    records = []
    for key, target in expected.items():
        figure = key.startswith("fig")
        actual = (
            (RESULTS / ("figures" if figure else "tables") / key)
            .read_text(encoding="utf-8")
            .strip()
        )
        if figure:
            actual = re.search(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", actual, re.S)[0]
        records.append(
            dict(
                block=key,
                rows_or_lines=sum(l.strip() != r"\midrule" for l in target.splitlines()),
                match=target == actual,
                sha256=hashlib.sha256(actual.encode()).hexdigest(),
            )
        )
    if write:
        save_csv(RESULTS / "paper_check.csv", records)
    mismatches = [r["block"] for r in records if not r["match"]]
    assert not mismatches, mismatches
    print("12 tables and 3 native TikZ figures match the paper.")
