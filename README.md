# Agreement-based RNA ensembles can lose crossings despite stable all-pair F1

Sepehr Maleki and Min Xu

This release reproduces the primary analyses from stored predictions and feature matrices. The primary output of CParty is its named minimum free energy (MFE) structure. The [original analysis](https://github.com/sepehrmaleki369/RNA-crossing-ensembles/releases/tag/v1.0.0) used a mix of outputs and has a separate code and data version.

## Score new RNA structures

[RNA crossing scores](crossing-score/README.md) computes all-pair F1, crossing-status matches and correct crossing partners for dot-bracket structures or pair lists. This standalone tool requires Python 3.10 or later. It runs without the study data or a GPU.

```sh
python3 crossing-score/rna_crossing_score.py '([..).].' '(.[.)..]'
python3 crossing-score/rna_crossing_score.py --jsonl crossing-score/examples/toy.jsonl
```

The first example has one crossing-status match and no partner matches. The [v1.4.0 release](https://github.com/sepehrmaleki369/RNA-crossing-ensembles/releases/tag/v1.4.0) includes the standalone tool and the [ArchiveII single-candidate omissions](crossing-score/omissions.csv) for Tables S21 and S22. Follow the [replay instructions](crossing-score/README.md#reproduce-the-archiveii-omissions) to regenerate the table data.

## BPfold family holdouts

The [v1.3.0 archive](https://github.com/sepehrmaleki369/RNA-crossing-ensembles/releases/tag/v1.3.0) contains the exploratory BPfold predictions and replay for Tables S19 and S20. Extract the archive and follow BPfold/README.md after the primary replay.

## Crossing components and label sensitivity

[analysis/components.py](analysis/components.py) reproduces Tables S17 and S18 using the v1.1.0 predictions, the saved alternative UFold runs and the provider references. No additional data download is needed after the primary replay. Run the following commands from this checkout after completing the primary replay with the work directory `replay`. If you used tag v1.1.0 for that replay, switch back to the checkout containing this script first.

```sh
cp analysis/components.py replay/ISMB-2027/analysis/
python replay/ISMB-2027/analysis/components.py
```

The script checks all 3,865 alternative labels by interval dynamic programming and writes `replay/ISMB-2027/out/components.csv`. It counts components of interleaving base pairs with at least one edge. Exact matches require identical paired coordinates within a component. The output distinguishes partial recovery, coverage with additional pairs and exact matches. The 100 nt split is exploratory.


## Matched family controls

The [v1.2.0 add-on](https://github.com/sepehrmaleki369/RNA-crossing-ensembles/releases/tag/v1.2.0) contains numeric matrices and split IDs for all 18 matched comparisons. See [CPU replay instructions](matched/MATCHED.md) for supplementary Tables S15 and S16. The original primary replay below is unchanged.

## Run the analysis

1. Check out tag `v1.1.0` and download [ISMB-2027-data.zip](https://github.com/sepehrmaleki369/RNA-crossing-ensembles/releases/download/v1.1.0/ISMB-2027-data.zip).
2. Obtain the reference files following [DATA-SOURCES.md](DATA-SOURCES.md), including the Rfam 15.1 seed archive. Original benchmarks are excluded from the archive.
3. Use Python 3.13.3 with the pinned dependencies and a fresh replay directory. The replay uses CPU and requires about 2 GB of working space in addition to the reference files.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py /path/to/ISMB-2027-data.zip --references /path/to/sources --work replay
```

The runner verifies the archive manifest, restores references using the provider files and checks record identity. Pass `--verify-only` to stop after input verification. Omit `--references` with this flag for an archive-only integrity check. The full run removes the archived copies of the checked outputs, rebuilds them and checks their SHA-256 digests against `expected.sha256`. Library and hardware differences can affect floating-point results. The output root is `replay/ISMB-2027/out/`.

## Map from the paper to results

| Analysis | Output relative to the output root |
|---|---|
| Table 1, agreement, partner counts, family contrasts, Tables S3 and S5 | `uniform.json` |
| Table 2, all four refitted selectors and 72 omission fits | `all_selectors/summary.json`, `all_selectors/diagnostics/scores.csv`, `all_selectors/deadline_results/robustness.json` |
| Table 3, same-score matching, paired intervals and false flags | `mfe_sensitivity.json` |
| Table 4, per-RNA results, external comparisons | `cross_benchmark.json`, `cross_benchmark_per_rna.csv` |
| Figure 2, all 126 pools and matched positive-RNA analysis | `uniform_sweep.json` |
| Figures 1–3, S1 | `figures/` |
| IPknot substitutions and TS0 | `mfe_controls.json` |
| Coverage and ranking | `mfe_coverage.csv`, `all_selectors/diagnostics/ranking.csv` |
| Frozen Rfam comparison | `frozen_beta.json` |
| Five-feature and full ridge including all 81 ArchiveII blocks | `mfe_refit.json` |
| Alternative nesting rule | `../ufold_sensitivity/results/ufold_optimal.json` |

Checkpoints for the replay include 39 consensus and 509 two-vote status matches, 24 and 361 partner matches, and 26 and 70 flagged nested references. The refitted ridge beats consensus in 21 of 72 fitting-family omissions. The family-level analysis resamples the six families with positive references for crossing recall and all nine for all-pair F1. The matched pool comparison averages over the same 1,008 positive RNAs for each metric. Pools share candidates and test cases.

The runner uses the uniform scripts for primary results. Historical scripts and pilot results are retained for context. The earlier sequence-disjoint selector fitting procedure is distinct from the supplementary family-grouping pilot. The original exploratory weight-grid and mixed-output diagnostics belong to the v1.0.0 analysis.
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
