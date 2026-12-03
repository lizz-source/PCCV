# Historical first-revision record

This note records 26 November 2026 checks. The current release is 3.0.0; see MINOR_REVISION.md and verification/MINOR_PACKAGE_VALIDATION.json for the second revision.

# Final editorial check, 26 November 2026

This update synchronizes the display-table snapshots and reference-manager files
with the final revised manuscript. Reference 24 now includes its verified pages,
24027–24058. The numerical source programs, frozen inputs, trained checkpoints,
exact conditional targets and complete-game reference estimates are unchanged.

## Computational and writing assistance

OpenAI Codex (OpenAI; accessed October–November 2026) assisted with code
development, computational workflow refinement, result inspection, manuscript
drafting and editing, and plotting-code preparation. Numerical results were
produced by executable analyses of frozen inputs. Generated code, figures and
text were checked against archived outputs, numerical invariants and cited
sources. Methods Section 2.8 and the manuscript Acknowledgments disclose this
assistance. The authors take responsibility for the final work.

## Verification scope

The release preserves executable scripts, reference objects, source locks and
SHA-256 manifests. Packaging checks and independent checkpoint/reference checks
are distinct from a fresh-machine installation or a complete new training run.
See `verification/PACKAGE_VALIDATION.json` and `docs/REPRODUCIBILITY.md`.
