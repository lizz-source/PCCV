<<<<<<< HEAD
# Numerical files and interpretation

The root inventories identify exact bytes. The public software begins at the frozen processed inputs, not at raw reads. Names below are relative to this repository.

| Location | Contents and role |
| --- | --- |
| `base/inputs/` | Abundance, fixed annotation, official metadata snapshot and historical audit inputs |
| `base/results/` | Baseline models, split identifiers, all original controlled games, 108 carrier cases and their retained descriptive audits |
| `revision/frozen_submission/` | Frozen base inputs and outputs consumed by the expanded analysis scripts |
| `revision/reused_evidence/models/` | Internal identity, second row-permutation and diagnostic column-permutation checkpoints, histories and per-sample predictions |
| `revision/out/holdouts/` | Two added study designs, model objects, histories, predictions and exact/complete explanation objects |
| `revision/out/exact/` | 318 NPZ arrays containing coalition values and exact Shapley vectors: 216 eight-, 51 twelve- and 51 fourteen-carrier games |
| `revision/out/full/` | 18 complete-game NPZ objects with four independent 512-permutation references; these are estimated references |
| `revision/out/comparisons/` | Counted per-run recent-estimator results, including budget, calls, unique rows, run seed, status and attribution error |
| `revision/out/all_comparisons.csv` | Combined 15,972 controlled/conditional-real run records; the complete recent-method comparison is stored separately |
| `revision/out/ablation/` | Corrected component run outputs; historical no-mask outputs do not supply the revised comparison |
| `revision/out/*baseline*`, `*cross_model*` | Replacement baselines, signed top-k overlaps, magnitude summaries and training-seed comparisons |
| `publication/revision/tables/` | Reconstructed manuscript reporting tables, including the allocation comparison against complete references |
| `publication/manuscript_tables/`, `publication/supplementary_tables/` | Exact displayed table text, including equation text, exported from the current documents |
| `publication/case_study/` | All 78 carrier rows in the illustrative CM.29_WGS/ko02020 case |
| `verification/` | Checks actually completed during packaging, including model reloads, exact recomputation and baseline numerical tests |

`m` is the number of carrier players in a particular game, not catalogue size. Other carriers remain unchanged in conditional games. The conditional vector is a separate target and is not a subset of the complete-game Shapley vector. Carrier attribution is signed; a negative value differs from a mathematically null player.

`nl1` and related normalized absolute error columns divide the summed absolute attribution error by the total absolute reference attribution (with the declared numerical floor). Case means average sampling repetitions first. Controlled intervals resample mechanism seeds within a family; the main real intervals resample 15 verified subjects after averaging repetitions and within-subject pathways. An 18-case descriptive median and a verified-subject paired mean difference need not differ by the same amount.

Each row records its method, target and reference type. The five-repetition primary MC/PCCV complete-game comparison and the three-repetition six-method comparison have different descriptive medians. The protocol retains that distinction. See `revision/PROTOCOL.json`, the supplementary methods and `docs/REPRODUCIBILITY.md` before aggregating rows.

The second revision adds minor/ with the fixed control/schedule/timing evidence. Recent-method conditional records use 3/5/3 repeats for 8/12/14 carriers. The three submission archives (code, data, figures) restore one complete repository with shared relative paths; the full GitHub ZIP already contains them.
=======
# Numerical files and interpretation

The root inventories identify exact bytes. The public software begins at the frozen processed inputs, not at raw reads. Names below are relative to this repository.

| Location | Contents and role |
| --- | --- |
| `base/inputs/` | Abundance, fixed annotation, official metadata snapshot and historical audit inputs |
| `base/results/` | Baseline models, split identifiers, all original controlled games, 108 carrier cases and their retained descriptive audits |
| `revision/frozen_submission/` | Frozen base inputs and outputs consumed by the expanded analysis scripts |
| `revision/reused_evidence/models/` | Internal identity, second row-permutation and diagnostic column-permutation checkpoints, histories and per-sample predictions |
| `revision/out/holdouts/` | Two added study designs, model objects, histories, predictions and exact/complete explanation objects |
| `revision/out/exact/` | 318 NPZ arrays containing coalition values and exact Shapley vectors: 216 eight-, 51 twelve- and 51 fourteen-carrier games |
| `revision/out/full/` | 18 complete-game NPZ objects with four independent 512-permutation references; these are estimated references |
| `revision/out/comparisons/` | Counted per-run recent-estimator results, including budget, calls, unique rows, run seed, status and attribution error |
| `revision/out/all_comparisons.csv` | Combined 15,972 controlled/conditional-real run records; the complete recent-method comparison is stored separately |
| `revision/out/ablation/` | Corrected component run outputs; historical no-mask outputs do not supply the revised comparison |
| `revision/out/*baseline*`, `*cross_model*` | Replacement baselines, signed top-k overlaps, magnitude summaries and training-seed comparisons |
| `publication/revision/tables/` | Reconstructed manuscript reporting tables, including the allocation comparison against complete references |
| `publication/manuscript_tables/`, `publication/supplementary_tables/` | Exact displayed table text, including equation text, exported from the current documents |
| `publication/case_study/` | All 78 carrier rows in the illustrative CM.29_WGS/ko02020 case |
| `verification/` | Checks actually completed during packaging, including model reloads, exact recomputation and baseline numerical tests |

`m` is the number of carrier players in a particular game, not catalogue size. Other carriers remain unchanged in conditional games. The conditional vector is a separate target and is not a subset of the complete-game Shapley vector. Carrier attribution is signed; a negative value differs from a mathematically null player.

`nl1` and related normalized absolute error columns divide the summed absolute attribution error by the total absolute reference attribution (with the declared numerical floor). Case means average sampling repetitions first. Controlled intervals resample mechanism seeds within a family; the main real intervals resample 15 verified subjects after averaging repetitions and within-subject pathways. An 18-case descriptive median and a verified-subject paired mean difference need not differ by the same amount.

Each row records its method, target and reference type. The five-repetition primary MC/PCCV complete-game comparison and the three-repetition six-method comparison have different descriptive medians. The protocol retains that distinction. See `revision/PROTOCOL.json`, the supplementary methods and `docs/REPRODUCIBILITY.md` before aggregating rows.
>>>>>>> b632070c7337c619fd48ebcaa45c2d003e6b6c54
