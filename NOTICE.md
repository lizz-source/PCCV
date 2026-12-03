# License scope and third-party material

The MIT license applies to the original software and accompanying project documentation. Third-party dependencies are installed from their upstream distributions and retain their own licenses; they are not vendored here.

The MIT license does not relicense the upstream microbiome profiles, the downloaded curatedMetagenomicData metadata snapshot, or other third-party input material. Their original resource and study terms continue to apply. See DATA_PROVENANCE.md. Checkpoints and reference result tables are supplied for computational reproduction; the software license does not remove any applicable upstream data restrictions. This repository makes no claim to ownership of the original study data or publication copyrights.

The historical base folder retains its independent PolySHAP implementation. The revised recent-method comparisons use locked author sources for OddSHAP and RegressionMSR, with LeverageSHAP and PolySHAP variants supplied by the OddSHAP suite. Those sources are downloaded separately and checked against revision/AUTHOR_SOURCE_MANIFEST.csv; this release neither bundles them nor changes their terms. The exact repeated-token calculation uses proportional-attention multiplicity correction. Precedents and comparison scope are documented in base/docs/METHODS.md, docs/THIRD_PARTY_SOURCES.md and the revised manuscript.
