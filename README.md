# Agreement-based RNA ensembles can lose crossings despite stable all-pair F1

Sepehr Maleki and Min Xu

This repository contains the scoring and refitting code for the ISMB 2027 study.
Download the matching [ISMB-2027-data.zip](https://github.com/sepehrmaleki369/rna-crossing-ensembles/releases/download/v1.0.0/ISMB-2027-data.zip) from [release v1.0.0](https://github.com/sepehrmaleki369/rna-crossing-ensembles/releases/tag/v1.0.0). It contains the candidate predictions,
ordered split identifiers, feature matrices, saved decisions, figures, and checksums for the reference records. Obtain the original benchmark files separately using [the source instructions](DATA-SOURCES.md). The checksum in `manifest.sha256` binds this
checkout to that data release.

## Reproduce the results

Use Python 3.13.3, the matching data archive and the extracted reference files. The replay runs on CPU.
The working directory must be new. Allow approximately 2 GB of free disk space in addition to the original reference files.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py /path/to/ISMB-2027-data.zip --references /path/to/sources --work replay
```

The runner checks the archive, reconstructs the reference records in the new work directory and verifies their identities before scoring. Use `--verify-only` to stop before the analysis. Without `--references`, this option verifies only the archive. The output root is `replay/ISMB-2027/`.

| Result | Output under the output root |
|---|---|
| Table 1 and supplement Tables S6–S7 | `out/partner.json` |
| Table 2 and nine family holdouts | `analysis/selectors/diagnostics/scores.csv` |
| All 72 family-omission refits | `analysis/selectors/deadline_results/robustness.json` |
| Two-stage analysis | `out/remedy.json` |
| Table 4, paired counts and per-RNA metrics | `out/cross_benchmark.json`, `out/cross_benchmark_per_rna.csv` |
| Table S8, nine IPknot substitutions | `out/matched_pool.json` |
| Figures 1–3 | `out/figures/` |
| TS0 identity, β-grid, CParty and calibration checks | `out/review_checks.json` |
| Risk and coverage | `out/coverage.csv` |
| UFold nesting sensitivity | `ufold_sensitivity/results/ufold_optimal.json` |

The replay should recover 39 consensus crossing matches, 509 with two votes,
and 23 ridge wins in 72 omission refits. The nesting comparison should give
8,462 original and 5,538 alternative-label matches across 3,865 RNAs. Table 4 should show 361 two-vote partner matches in ArchiveII and 800 in PseudoBase.

## Scope

The replay starts from saved candidate structures and features. It refits the
learned selectors and recomputes the reported scores. Full regeneration of
the original candidate pool, neural checkpoints, feature matrices and
upstream pair calibrators needs additional training assets and external tools.
The original project scripts under `upstream/` are included for provenance.
Their separate setup instructions refer to research archives outside this release.

The alternative-label experiment has its own training script. To retrain, use
a fresh extraction in a separate GPU environment, install `requirements-gpu.txt`
and run `python ufold_sensitivity/run.py` from the prepared replay root.
Move the supplied `ufold_sensitivity/results/` folder aside first. Completed
folds are skipped automatically. The original run used five Colab folds and
four RTX 5090 folds. GPU training can vary across environments. The CPU
comparison uses the saved predictions.

For the uniform CParty check, use `python analysis/run_cparty.py /path/to/CParty`
from the extracted root. This requires a separately compiled CParty installation.
The supplied MFE predictions are already available to the CPU replay.

## Provenance

The upstream scripts come from project commit `7f3f9df`. The two UFold copies
include the upstream MIT license. Original benchmark records retain the terms
of their respective providers. See [data sources](DATA-SOURCES.md) for the source files and the checks applied to each record.
