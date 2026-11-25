# Locked author sources

The evaluated source-tree objects and retrieval date are recorded in `revision/external_sources.json`. The downloader uses the author repositories FFmgll/oddshap and rtealwitter/regressionMSR at those locked objects. It verifies individual source files against `revision/AUTHOR_SOURCE_MANIFEST.csv`. The counted adapters are original software in `revision/src/estimators.py`; they retain the author implementations' declared sampling options and expose query use and time.

The source and runtime distributions are obtained separately under their upstream terms. This release does not bundle their source trees, compiled extensions or installed runtime libraries. The original software MIT license does not grant additional rights over upstream code, data or font files. The tested setup and the source hash inventory identify the evaluated code even when a later default branch changes.

LeverageSHAP and fixed-frontier PolySHAP use the corresponding author-suite variants. OddSHAP retains the author low-budget fallback and factor of ten. RegressionMSR uses tree and linear proxies, ten folds and paired draws with replacement. A full ControlSHAP feature-background pipeline has not been evaluated; its comparison in the manuscript is structural. Do not relabel the quadratic PCCV cancellation ablation as a ControlSHAP reproduction.
