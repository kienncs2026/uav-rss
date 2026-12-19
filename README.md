# Radial Waypoint Design for UAV RSS Localization Under Correlated Shadowing

### Running the package

Use 64-bit Python 3.12 and a virtual environment. Extract to a short writable path and start in the directory with `run.py`. The first command needs only the Python standard library.

```text
python run.py integrity
python -m pip install -r requirements.txt
python run.py verify
python run.py assets
python run.py full --jobs 4
```

| Mode | Operation |
|---|---|
| `integrity` | Check each archived file against SHA-256. |
| `verify` | Check integrity, the primary rational bounds, the 160 Proposition 5 endpoints, interval continuity, measured coverage, numerical claims, 12 table bodies and three TikZ pictures. This is the default. |
| `assets` | Stage saved results in a new directory and regenerate the 12 tables, three TikZ sources and seven visualizations. |
| `full` | Start from the measurement inputs and the supplied Proposition 5 witnesses. Reselect trajectories, simulate observations, refit channels, generate the finite partitions and perform a second rational replay of the final partitions. Rebuild the figures and tables. |

The last two modes use `build/<mode>-<timestamp>/`. Use `--out new_folder` to choose a fresh folder. The supplied results stay untouched. Worker processes use one BLAS thread each. Reduce `--jobs` to 1 or 2 on memory-limited machines. Keep Python assertions enabled.

For an exact comparison with the extracted Overleaf project, give its directory to `--paper`. It is optional. A snapshot of the 12 table bodies and three TikZ blocks is included for offline checks. The optional `--v26-data` flag takes the directory of the original 37 CSV files and the original NPZ supplied with the TVT package.

```text
python run.py verify --paper ../overleaf
python run.py full --jobs 4 --paper ../overleaf --out build/new_run
```

To check only the rational numerical evidence, use `python -m analysis.replay`. Adding `--full --jobs 4` also recomputes the 2,264 Table I and mixture endpoints and writes replay sites and floors under `results/data/`. Use the main entry point for isolated runs.

### Evidence included with the release

| File | Meaning |
|---|---|
| `results/paper_check.csv` | Equality of the regenerated numeric bodies of all 12 tables and the three native TikZ graphics with the received standalone Overleaf sources. |
| `results/claims.csv` | 76 checks on the reported numerical results, including the corrected bootstrap endpoint bound. |
| `results/reference_check.csv` | File-level comparisons with the received CSV files, plus four arrays of 4,096 × 6 trial errors. |
| `results/logs/received_full_replay.log` | The original verifier run with its full option on the received partitions. Its inherited label “Table III to Fig.1(c)” refers to Table IV in the final paper. |
| `results/logs/replay.log` | The new verifier, including the additional derivative-based tangent proposals. |
| `results/data/replay_sites.csv` | Two rational tangent sites and two floors per final cell. Divide integer floors by 10¹². |
| `results/environment.json` | Software and worker settings used for the supplied run. |
| `results/figures/`, `results/tables/` | Regenerated figures, native TikZ and TeX table rows. |
| `formal_verification/` | Original partial Lean 4 package for V18, including its own notes, four checksums and historical logs. These were checked for integrity. The Python rerun did not execute Lean. |

### Experiment map

| Article or supplement | Entry points and outputs |
|---|---|
| III and IV-A | `scripts/panels.py` evaluates the regular-polygon and KKT curves. The Gaussian sampled curve gives a numerical illustration. |
| IV-B and IV-C | `analysis/exact.py`, `exact_ext.py`, `kappa_cells.py`, `biexp_cells.py`, `biexp_split.py`, `replay.py`. Table I uses 1,045 cells. The exponential mixture adds 87 cells. The Proposition 5 input has 160 rows, all recomputed with exact rational comparisons. |
| IV-D, IV-E, S-VI | `analysis/accel_energy.py` calculates 36 mission rows and eight threshold rows. The grid has 20,988 points per setting. The return leg has no settling credit. |
| V-A to V-C, S-III | `experiments/identifiability/`, `experiments/bayesian/` and `experiments/radial_design/ambiguity.py` cover the inversion bound, rank, near-center behavior, marginalization, four geometry families and paired posterior errors. |
| V-D, S-II | `experiments/radial_design/paired.py` uses 53 candidates per family. `pilot.py` reproduces the separate 2,048-trial result. `scripts/intervals.py` uses two distinct families of four contrasts. |
| V-E | `analysis/selection.py` uses a shared route generator and the Table IV winners selected in the current run. Four independent seeds per prior give 4,096 draws per prior. The family of 16 includes all four RMSE-selected contrasts. Table V displays 12 of the 16. |
| S-IV and S-V | `experiments/energy_tradeoff/` covers the two expenditure rules and 20-packet test. `experiments/multi_device/` repeats the 72 layouts with five methods and two correlation lengths. Positive differences in `multi_contrasts.csv` mean split minus the indicated method. |
| S-VII | `experiments/calibration.py` refits the LoRa and AFAR data and prices the applicable route at each of 65 median vertical separations. `measured_ratios.csv` preserves the historical midrange diagnostic. Table S-VII uses the actual run medians. |

The optional command `python -m scripts.vector_check ../overleaf` uses `pypdf==6.21.4` to compare clipped line paths in the original and regenerated panels at normalized axis coordinates. The release log in `results/vector_check.csv` includes 114 clipped strokes (including grid lines). The check excludes text, marker symbols and transformed objects. The maximum bidirectional vertex-to-polyline distance is 0.00055 in normalized coordinates. The figure comparison uses a separate tolerance from the numerical checks.

### Preparing a release

The checksum list covers the exact bytes in the source archive. Git uses LF for text files on all platforms. To verify a download, keep the extracted files unchanged and run the commands above.

Maintainers should stage the intended release files, then run `python scripts/update_checksums.py` and stage `SHA256SUMS.txt`. The script reads the staged Git archive and checks it against the working files and the input hashes in `inputs/provenance.json`. After committing, test `python run.py verify` in a clean extraction of `git archive --format=zip -o ../uav-rss.zip HEAD` before publishing. Only the maintainer script requires Git.
