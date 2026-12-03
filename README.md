<<<<<<< HEAD
# Carrier level Shapley attribution revision release

This release accompanies **Efficient and Verifiable Carrier-Level Shapley Attribution for Pathway Sensitivity in Microbial Composition Models**, manuscript computers-4694784, second revision prepared on 30 November 2026. It contains the evaluated predictors, carrier games, exact repeated-token execution, PCCV and the expanded estimator and sensitivity audits.

The completed study defines and verifies model-conditioned carrier attribution. Scores depend on the predictor, selected annotation coordinate and replacement baseline. They are not measurements of pathway expression, metabolic flux or biological causality. PCCV improves on paired permutation sampling in several controlled and exact conditional settings; paired MC is more accurate in the complete real-game audit. The release retains both results.

## Second revision

Version 3.0.0 adds full-versus-endpoint cubic controls, independent-reference-half
checks, physical cost decomposition and common sampling across frozen models.
The active control direction and clipping bounds are documented alongside the
conditional gains. See `docs/MINOR_REVISION.md` and `minor/README.txt`.

After the standard integrity and first-revision verification commands below, run:

```text
python run_minor.py verify --neural-spotcheck
```

The runner materializes its locked foundation files from the merged release, then
uses an isolated work folder. It adds no new model training. The publishing package
keeps the numerical evidence and omits private author-review working documents.

## Extract and check

Extract **Supplementary_Code_S1.zip**, **Supplementary_Data_S1.zip** and **Figures.zip into the same empty directory**. Their repository-relative paths are complementary. Figures.zip restores the publication artwork required by the complete-file inventory; the code ZIP avoids duplicating those image bytes. Supplementary.zip contains the Data ZIP, Supplementary Information and the unchanged case CSV. The supplied full repository folder and GitHub-ready ZIP already contain all parts.

With Python 3.12:

```text
python scripts/check_release.py
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r base/requirements-cpu.txt
.venv\Scripts\python.exe run_revision.py --mode verify
```

On Linux use `.venv/bin/python` in place of the Windows interpreter path. Integrity checking uses only the standard library. Numerical verification needs the pinned base dependencies and does not import the recent-method packages. It independently reloads 60 checkpoint objects, recomputes 318 exact internal reference vectors and runs the baseline numerical tests in a fresh working copy. Read `verification/PACKAGE_VALIDATION.json` for the commands and checks actually executed during preparation.

## Layout

- `base/` preserves the original computational release, its inputs, checkpoints, source, tests and baseline figure code. Its historical README and figure numbers describe that release.
- `revision/` contains the added source, frozen submission inputs, representation controls, study holdouts, exact and complete reference arrays, counted comparisons, ablations, sensitivity outputs and source locks.
- `publication/figures/` contains the eleven current manuscript figures, numbered using `publication/figure_number_map.json`; the PNG bytes match the revised manuscript.
- `publication/revision/` contains the revised plotting and numeric reporting sources. `publication/manuscript_tables/` and `publication/supplementary_tables/` preserve display tables; the raw analysis files remain under `base/results` and `revision/out`.
- `publication/case_study/` retains all 78 carriers in CM.29_WGS/ko02020, with abundance, annotation, signed contributions and ranks.
- `DATA_MANIFEST.csv`, `SOURCE_MANIFEST.csv` and `RELEASE_MANIFEST.csv` provide root SHA-256 inventories. Nested manifests belong to the historical base snapshot.

There are 318 internal exact conditional games (216 with eight carriers, 51 with twelve and 51 with fourteen), plus 18 exact twelve-carrier games under the two additional holdout models. Eighteen complete internal games have four independent 512-permutation references each. Each additional holdout has 18 complete explanation audits from six communities and nine exact games from the first three communities. Complete-game references are estimates; exact conditional values do not equal a subset of the complete-game Shapley vector.

## Reproduce or retrain

```text
python -m pip install -r requirements.txt
python run_revision.py --mode reproduce
python run_revision.py --mode retrain
```

`verify` checks archived numerical objects. `reproduce` reuses trained models and regenerates expanded reference games, estimates, comparisons, ablations, holdout explanations and timing in an isolated copy. `retrain` additionally reruns the baseline training pipeline, the representation controls and the added holdout training. These full modes can be expensive and use Windows process-memory APIs for the archived timing workflow. They have been provided with fixed commands and source checks; the packaging run does not claim a new full retraining or a clean-machine full rerun. Read `docs/REPRODUCIBILITY.md` for stages, external setup and scope.

The runner creates a new directory under `runs/`; an explicit `--output-dir` must name a new or empty directory. It never overwrites the distributed reference evidence. Timing must run serially and will depend on hardware. Do not compare fresh timings with archived publication times as if they were identical experiments.

## Recent author implementations

OddSHAP and RegressionMSR sources are fetched separately at the locked objects recorded in `revision/external_sources.json`; their file hashes are in `revision/AUTHOR_SOURCE_MANIFEST.csv`. The tested LeverageSHAP and PolySHAP variants come from that OddSHAP suite. Calibration, screening and repeated endpoint rows count toward the ceiling; unique rows are also stored. No complete ControlSHAP reproduction is claimed.

The source downloader verifies the locked file hashes. On Windows the tested extension needs a compatible MinGW C++ compiler on PATH; it does not use a workstation-specific compiler path. Install dependencies separately. The author code and dependencies retain their own terms and are not relicensed by this repository. No third-party runtime libraries, local virtual environment or compiled machine-specific binaries are included.

## Figures and source tables

```text
python publication/publication_figures.py
```

This redraws the retained and revised figures without fitting a model. Times New Roman is required for publication rendering; `PCCV_TNR_FONT_DIR` can locate licensed font files for the base plotting code. The framework has editable SVG and PDF companions, and the other figures have the available original vector companions. The submission PNGs preserve the manuscript image bytes; redraw metadata can differ by environment.

## Provenance and terms

The reproducibility boundary begins with the frozen processed abundance and annotation matrices and official metadata snapshot. The archive does not reconstruct the full historical raw-sequencing or genome-annotation lineage. Original software uses the MIT license. Upstream data and third-party materials retain their own source terms; see `NOTICE.md`, `DATA_PROVENANCE.md` and `docs/THIRD_PARTY_SOURCES.md`. The repository address recorded in the manuscript is https://github.com/lizz-source/PCCV. This local package preparation does not assert that a new GitHub release, CI run or journal acceptance has occurred.
=======
# Carrier level Shapley attribution revision release

This release accompanies **Efficient and Verifiable Carrier-Level Shapley Attribution for Pathway Sensitivity in Microbial Composition Models**, manuscript computers-4694784, major revision prepared on 25 November 2026. It contains the evaluated predictors, carrier games, exact repeated-token execution, PCCV and the expanded estimator and sensitivity audits.

The completed study defines and verifies model-conditioned carrier attribution. Scores depend on the predictor, selected annotation coordinate and replacement baseline. They are not measurements of pathway expression, metabolic flux or biological causality. PCCV improves on paired permutation sampling in several controlled and exact conditional settings; paired MC is more accurate in the complete real-game audit. The release retains both results.

## Extract and check

Extract **Supplementary_Code_S1.zip** and **Supplementary_Data_S1.zip into the same empty directory**. Their relative paths are complementary; neither ZIP alone contains the entire runnable release. The supplied full repository folder and GitHub-ready ZIP already contain both parts.

With Python 3.12:

```text
python scripts/check_release.py
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r base/requirements-cpu.txt
.venv\Scripts\python.exe run_revision.py --mode verify
```

On Linux use `.venv/bin/python` in place of the Windows interpreter path. Integrity checking uses only the standard library. Numerical verification needs the pinned base dependencies and does not import the recent-method packages. It independently reloads 60 checkpoint objects, recomputes 318 exact internal reference vectors and runs the baseline numerical tests in a fresh working copy. Read `verification/PACKAGE_VALIDATION.json` for the commands and checks actually executed during preparation.

## Layout

- `base/` preserves the original computational release, its inputs, checkpoints, source, tests and baseline figure code. Its historical README and figure numbers describe that release.
- `revision/` contains the added source, frozen submission inputs, representation controls, study holdouts, exact and complete reference arrays, counted comparisons, ablations, sensitivity outputs and source locks.
- `publication/figures/` contains the eleven current manuscript figures, numbered using `publication/figure_number_map.json`; the PNG bytes match the revised manuscript.
- `publication/revision/` contains the revised plotting and numeric reporting sources. `publication/manuscript_tables/` and `publication/supplementary_tables/` preserve display tables; the raw analysis files remain under `base/results` and `revision/out`.
- `publication/case_study/` retains all 78 carriers in CM.29_WGS/ko02020, with abundance, annotation, signed contributions and ranks.
- `DATA_MANIFEST.csv`, `SOURCE_MANIFEST.csv` and `RELEASE_MANIFEST.csv` provide root SHA-256 inventories. Nested manifests belong to the historical base snapshot.

There are 318 internal exact conditional games (216 with eight carriers, 51 with twelve and 51 with fourteen), plus 18 exact twelve-carrier games under the two additional holdout models. Eighteen complete internal games have four independent 512-permutation references each. Each additional holdout has 18 complete explanation audits from six communities and nine exact games from the first three communities. Complete-game references are estimates; exact conditional values do not equal a subset of the complete-game Shapley vector.

## Reproduce or retrain

```text
python -m pip install -r requirements.txt
python run_revision.py --mode reproduce
python run_revision.py --mode retrain
```

`verify` checks archived numerical objects. `reproduce` reuses trained models and regenerates expanded reference games, estimates, comparisons, ablations, holdout explanations and timing in an isolated copy. `retrain` additionally reruns the baseline training pipeline, the representation controls and the added holdout training. These full modes can be expensive and use Windows process-memory APIs for the archived timing workflow. They have been provided with fixed commands and source checks; the packaging run does not claim a new full retraining or a clean-machine full rerun. Read `docs/REPRODUCIBILITY.md` for stages, external setup and scope.

The runner creates a new directory under `runs/`; an explicit `--output-dir` must name a new or empty directory. It never overwrites the distributed reference evidence. Timing must run serially and will depend on hardware. Do not compare fresh timings with archived publication times as if they were identical experiments.

## Recent author implementations

OddSHAP and RegressionMSR sources are fetched separately at the locked objects recorded in `revision/external_sources.json`; their file hashes are in `revision/AUTHOR_SOURCE_MANIFEST.csv`. The tested LeverageSHAP and PolySHAP variants come from that OddSHAP suite. Calibration, screening and repeated endpoint rows count toward the ceiling; unique rows are also stored. No complete ControlSHAP reproduction is claimed.

The source downloader verifies the locked file hashes. On Windows the tested extension needs a compatible MinGW C++ compiler on PATH; it does not use a workstation-specific compiler path. Install dependencies separately. The author code and dependencies retain their own terms and are not relicensed by this repository. No third-party runtime libraries, local virtual environment or compiled machine-specific binaries are included.

## Figures and source tables

```text
python publication/publication_figures.py
```

This redraws the retained and revised figures without fitting a model. Times New Roman is required for publication rendering; `PCCV_TNR_FONT_DIR` can locate licensed font files for the base plotting code. The framework has editable SVG and PDF companions, and the other figures have the available original vector companions. The submission PNGs preserve the manuscript image bytes; redraw metadata can differ by environment.

## Provenance and terms

The reproducibility boundary begins with the frozen processed abundance and annotation matrices and official metadata snapshot. The archive does not reconstruct the full historical raw-sequencing or genome-annotation lineage. Original software uses the MIT license. Upstream data and third-party materials retain their own source terms; see `NOTICE.md`, `DATA_PROVENANCE.md` and `docs/THIRD_PARTY_SOURCES.md`. The repository address recorded in the manuscript is https://github.com/lizz-source/PCCV. This local package preparation does not assert that a new GitHub release, CI run or journal acceptance has occurred.
>>>>>>> b632070c7337c619fd48ebcaa45c2d003e6b6c54
