# Second revision evidence

The 30 November 2026 release retains the original primary analyses and adds the
focused experiments requested in round two. The manuscript clean and current-round
marked versions use the same retained content. The scientific source files below
support the new text; author response letters and private review records are not
part of this repository.

- `minor/results/control_comparison_runs.csv`: 10,260 records, six fixed methods,
  forty controlled and 51 real twelve-carrier games, five repetitions, two query
  accounting modes. Controlled ceilings are 16/32/64; real uses 32.
- `minor/results/control_vectors/`: all inputs, exact vectors and estimates.
- `minor/results/common_schedule/`: masks, values and 216 vectors from eighteen
  contexts, training seeds 11/22/33 and two shared sampling plans.
- `minor/results/reference_half_sensitivity.csv`: the existing complete-reference
  sensitivity analysis, preserving archived intervals and independently checked points.
- `minor/results/neural_timing_runs.csv` and `neural_timing_counterbalanced_runs.csv`:
  thirty initial and thirty-six additional physical timing runs. These omit diagnostic
  standard-error calculation uniformly; the original complete-API timing is separate.
- `publication/supplementary_tables/Table_S09.csv` through `Table_S13_B.csv` and
  `publication/supplementary_figures/`: current supplementary display assets.

The effective control under reverse pairing is the endpoint-weighted cubic direction.
Full and endpoint-only unclipped estimates agree to floating-point precision at the
tested nondegenerate scales. Full coefficient clipping changes the effective bound;
unit-cubic clipping is a different estimator. Fixed-ceiling endpoint gains can arise
from an extra reverse pair. The focused simplification is not substituted for every
earlier experiment. Exact compression, model-query counts and estimator arithmetic
are reported separately. Common schedules show remaining model dependence.

The recent-method real comparison has 3/5/3 repetitions for 8/12/14 carriers, respectively.
The primary exact MC/PCCV audit has twenty repetitions. The primary complete audit
has five; the six-method complete comparison uses the same first three for all methods.
The earlier display-table values already match those records. The second revision
corrects the descriptions and captions, rather than relabeling the raw runs.

Use `python scripts/check_release.py` for all merged-file hashes and
`python run_minor.py verify --neural-spotcheck` for the new numerical checks.
`python run_revision.py --mode verify` retains the earlier 60-checkpoint/318-reference
audit. Installation and full retraining remain separate from completed verification.
