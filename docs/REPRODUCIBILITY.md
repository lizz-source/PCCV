<<<<<<< HEAD
# Reproduction stages and verification scope

Use Python 3.12. The base CPU requirements suffice for `verify`; install root `requirements.txt` for expanded comparisons. Keep code and data extracted in one root. `python scripts/check_release.py` validates bytes and query ceilings without scientific dependencies. The archived full timing workflow uses Windows process-memory APIs. Use Windows for the complete supplied `reproduce`/`retrain` commands; non-Windows users can run the numerical stages separately after configuring the upstream extension and replacing the platform-specific memory measurement. The packaging verification was performed on Windows.

`python run_revision.py --mode verify` creates a new working copy, calls `revision/src/verify_evidence.py` and the baseline numerical tests, then writes `run_summary.json`. It reloads 40 controlled predictors and 20 composition checkpoint objects and recomputes all 318 internal exact reference vectors. It does not refit models, regenerate high-budget reference predictions or assert biological validity.

`python run_revision.py --mode reproduce` creates another copy, sets up locked author sources, resets only copied reference/comparison caches and runs these stages in order:

1. `real_references.py --part exact`, `--part full`, `--part null`.
2. `compare.py --part certify`, `--part controlled`, `--part real`, then `compare_full.py`.
3. `replay_and_nulls.py`, `poly_rank_audit.py`, `ablation.py`, `cubic_structure.py`.
4. `audits.py`, `holdout_explanations.py`, `summarize.py`, `matched_stability.py`, `balanced_contexts.py`.
5. `compute_benchmarks.py` serially after other calculations stop, followed by independent reference/checkpoint verification.

All scripts above are under `revision/src`. Exact enumeration up to fourteen carriers and complete 2,048-permutation references can take substantial time. The full modes regenerate results in the run copy; reference bytes in the release remain untouched. The runner keeps trained holdout models in reproduce mode. Existing representation and baseline arrays are explicit frozen inputs to the added summaries.

`python run_revision.py --mode retrain` first runs the baseline retraining pipeline in its own work copy, then the internal representation controls and baseline/cross-seed analyses under `revision/initial_scripts`, retrains the two added holdouts and runs the reproduce stages. The historical no-mask ablation source is retained under `revision/historical_scripts` for traceability only; its indexing issue is corrected in `revision/src/ablation.py`, which supplies the reported component results. Historical pooled summaries never replace the revised game-level tables.

Recent methods use locked author sources. `revision/src/download_external.py --build-windows` fetches the pinned code and builds the tested Windows extension with a compatible MinGW compiler on PATH. The tested build was Windows CPython 3.12; other platforms require an upstream-compatible build setup. A prepared author-source directory can be passed as `--external-dir`. Source hashes must match `revision/AUTHOR_SOURCE_MANIFEST.csv`. Third-party source and runtime installation is separate from numerical-object verification.

The release records both matched query ceilings and actual calls, including probes, screening and repeated endpoints. Exact subset targets and high-budget complete references have different meanings. Controlled uncertainty uses mechanism games after averaging repetitions; the principal real intervals use fifteen verified subject clusters after averaging repeated estimates and within-subject pathways. Additional-holdout exact comparisons are descriptive over three communities per study. Fixed baselines, target distances and training-seed schedules are stored with the outputs.

The packaging verification runs in the declared local environment and from the delivered archives. It is not a clean-machine installation, a new remote CI result or a complete second retraining run. CPU timings may change across runs. Frozen matrices support reproduction of the evaluated model and attribution pipeline; reconstruction of the full historical raw-read and annotation lineage is outside this package.


## Second revision diagnostics

Run `python run_minor.py verify --neural-spotcheck` after merging code and data.
See `minor/README.txt` for inspect, summarize, fresh-control and fresh-neural modes.
They preserve original evidence in new work folders; physical timing runs serially.

For version 3.0.0, extract Figures.zip alongside the code and data ZIPs before the complete-file integrity check. Publication figure paths are preserved in that archive.
=======
# Reproduction stages and verification scope

Use Python 3.12. The base CPU requirements suffice for `verify`; install root `requirements.txt` for expanded comparisons. Keep code and data extracted in one root. `python scripts/check_release.py` validates bytes and query ceilings without scientific dependencies. The archived full timing workflow uses Windows process-memory APIs. Use Windows for the complete supplied `reproduce`/`retrain` commands; non-Windows users can run the numerical stages separately after configuring the upstream extension and replacing the platform-specific memory measurement. The packaging verification was performed on Windows.

`python run_revision.py --mode verify` creates a new working copy, calls `revision/src/verify_evidence.py` and the baseline numerical tests, then writes `run_summary.json`. It reloads 40 controlled predictors and 20 composition checkpoint objects and recomputes all 318 internal exact reference vectors. It does not refit models, regenerate high-budget reference predictions or assert biological validity.

`python run_revision.py --mode reproduce` creates another copy, sets up locked author sources, resets only copied reference/comparison caches and runs these stages in order:

1. `real_references.py --part exact`, `--part full`, `--part null`.
2. `compare.py --part certify`, `--part controlled`, `--part real`, then `compare_full.py`.
3. `replay_and_nulls.py`, `poly_rank_audit.py`, `ablation.py`, `cubic_structure.py`.
4. `audits.py`, `holdout_explanations.py`, `summarize.py`, `matched_stability.py`, `balanced_contexts.py`.
5. `compute_benchmarks.py` serially after other calculations stop, followed by independent reference/checkpoint verification.

All scripts above are under `revision/src`. Exact enumeration up to fourteen carriers and complete 2,048-permutation references can take substantial time. The full modes regenerate results in the run copy; reference bytes in the release remain untouched. The runner keeps trained holdout models in reproduce mode. Existing representation and baseline arrays are explicit frozen inputs to the added summaries.

`python run_revision.py --mode retrain` first runs the baseline retraining pipeline in its own work copy, then the internal representation controls and baseline/cross-seed analyses under `revision/initial_scripts`, retrains the two added holdouts and runs the reproduce stages. The historical no-mask ablation source is retained under `revision/historical_scripts` for traceability only; its indexing issue is corrected in `revision/src/ablation.py`, which supplies the reported component results. Historical pooled summaries never replace the revised game-level tables.

Recent methods use locked author sources. `revision/src/download_external.py --build-windows` fetches the pinned code and builds the tested Windows extension with a compatible MinGW compiler on PATH. The tested build was Windows CPython 3.12; other platforms require an upstream-compatible build setup. A prepared author-source directory can be passed as `--external-dir`. Source hashes must match `revision/AUTHOR_SOURCE_MANIFEST.csv`. Third-party source and runtime installation is separate from numerical-object verification.

The release records both matched query ceilings and actual calls, including probes, screening and repeated endpoints. Exact subset targets and high-budget complete references have different meanings. Controlled uncertainty uses mechanism games after averaging repetitions; the principal real intervals use fifteen verified subject clusters after averaging repeated estimates and within-subject pathways. Additional-holdout exact comparisons are descriptive over three communities per study. Fixed baselines, target distances and training-seed schedules are stored with the outputs.

The packaging verification runs in the declared local environment and from the delivered archives. It is not a clean-machine installation, a new remote CI result or a complete second retraining run. CPU timings may change across runs. Frozen matrices support reproduction of the evaluated model and attribution pipeline; reconstruction of the full historical raw-read and annotation lineage is outside this package.
>>>>>>> b632070c7337c619fd48ebcaa45c2d003e6b6c54
