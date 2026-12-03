Second-round numerical diagnostics — 30 November 2026

Run from the merged repository root:
  python run_minor.py inspect
  python run_minor.py verify
  python run_minor.py verify --neural-spotcheck
  python run_minor.py summarize
  python run_minor.py fresh-control
  python run_minor.py fresh-neural

The root entry verifies and materializes 131 locked files already present under
base/, revision/ and publication/. They are not duplicated in the delivery ZIPs.
Its only writing target is minor/foundation/, which is ignored by git except for
the frozen MANIFEST.csv. Subsequent runs use new minor/cache/ work directories.
Original reference outputs remain unchanged.

verify replays 10,260 focused estimates and 216 common-schedule vectors, checks
91 exact game vectors independently, and audits counts, efficiency, nulls and locks.
It uses cached coalition/query values. --neural-spotcheck also executes 774 fresh
forward rows. summarize rebuilds statistics and five figure sets; fresh-control
recomputes all focused estimates from the exact coalition tables. fresh-neural
re-evaluates common schedules and both physical timing series serially, with no
retraining. Fresh timings require interpretation and must not overwrite reported
measurements or be run concurrently with other computational jobs.

The original clipped PCCV remains the primary fully evaluated implementation.
Endpoint-only controls are fixed structural diagnostics on forty controlled and
51 real twelve-carrier games, five repetitions, two accounting modes. Unit clipping
and clipping the fitted full surrogate have different effective bounds. Protocol
and source locks precede the comparisons. The shared-schedule design uses eighteen
complete contexts, three frozen models and two common plans. Reference halves are
approximate sensitivity references, not exact truth or independent studies.

The physical timing implementation omits diagnostic standard errors uniformly;
point vectors were checked against the original API. Query wrapper, non-query work
and least-squares fitting are separate columns. Both initial and counterbalanced
series are retained. No new clean-machine installation or biological validation
is claimed. See the supplementary Methods S7 and docs/MINOR_REVISION.md for scope.
