# Supplementary Data S1

Extract this archive and Supplementary Code S1 into the same new root. Data files retain their relative paths and a SHA-256 inventory in DATA_MANIFEST.csv. The code package provides the root integrity and execution scripts.

`base` retains the original matrices, official metadata snapshot, prediction and controlled checkpoints, partitions, original per-case results and case study. `revision/frozen_submission` identifies the inputs used by the added experiments. `revision/reused_evidence` contains the added representation models and the explicitly reused baseline and cross-seed arrays, with provenance records. `revision/out` contains all expanded exact and complete reference objects, model histories, holdout designs, individual comparisons and statistical summaries. `publication` adds current display-table data and the full 78-carrier example.

`revision/out/exact` has 318 exact conditional references, and `revision/out/full` has eighteen complete games with four independent 512-permutation reference vectors. The two added holdout folders retain eighteen additional exact twelve-carrier arrays in total. Complete-game high-budget values are estimates. The archive retains signed scores, case and pathway identifiers, repeated-run seeds or labels and counted query rows where applicable. The README and supplementary methods explain the independent units and target definitions.

The package begins with frozen processed inputs and does not reconstruct the full historical sequencing/annotation lineage. Data and third-party materials retain their applicable source terms; see DATA_PROVENANCE.md and NOTICE.md. Original software's MIT license does not relicense these materials.
