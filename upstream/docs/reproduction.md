# Reproducing the experiments

## Saved features

The NumPy archives use float64 arrays and contain no pickled objects. Each file stores the ordered candidate names in methods and the feature names in sequence_columns and candidate_columns. The sequence array has one row per RNA. The candidate array has one row per RNA and one column group for each of the nine candidates. The f1 array holds the exact base-pair F1 for each candidate on each RNA.

VL0 supplies the bpRNA fitting data. TS0 and bpnew use the same fitted selector. The ArchiveII files each contain an outer test family and two sets of fitting arrays, prefixed original_ and out_of_fold_. The training_families and training_counts arrays describe the order of the fitting rows. The out-of-fold models excluded the fitting examples used to score them. The two fits use the same test arrays.

The compressed archiveii_pairs.json.gz file contains a record for each of the 3,865 held-out RNAs. Each record has a name, reference pairs and candidate predictions. The pairs use zero-based indices. The [decision records](../paper/bicob/data/journal_decisions.json) identify the selected candidate for each rule. The scoring script checks the counts of crossing pairs and the exact all-pair scores.

To regenerate the feature arrays and pair sets from the local archives, run the commands below with the archive directory passed as the argument. These commands overwrite the exported feature files.

```sh
python code/export_features.py "/path/to/Research server"
python paper/bicob/score_all_pairs.py "/path/to/Research server" --export
```

## Rebuild the plots

```sh
python paper/bicob/workflow.py
python paper/journal/figures.py
python paper/journal/structure_plots.py
python paper/acm-bcb/figures.py
```

The journal scripts also generate the graphical abstract. The BICOB manuscript uses four of the journal plots and its own workflow diagram.

## Full training and inference

The local project archive is located in the Research server folder of RNA Secondary Structure. Its file-inventory.json lists the original paths and file sizes. The input-datasets archive contains the raw benchmarks, the processed-data-and-dependencies archive contains the UFold inputs and external resources, and the model-checkpoints archive contains the 198 training runs. The reports and large-results archives contain saved features, predictions and evaluation outputs. The two smaller script archives hold earlier versions of the experiment launchers.

Use a separate working directory with at least 25 GB of free space for the full restore. The original inputs include Python pickles, so use only the trusted research archives. The example below assumes a clean clone and the original archive directory. It extracts only the data and outputs needed by the project code.

```sh
archives="/path/to/Research server"
mkdir -p logs results/analysis models external tools
tar -xf "$archives/input-datasets.tar.gz" data_raw
tar -xf "$archives/processed-data-and-dependencies.tar.gz" code/UFold/data code/UFold/models external
tar -xf "$archives/model-checkpoints.tar" models
tar -xf "$archives/reports.tar.gz" results models
tar -xf "$archives/large-results.tar.gz" results
```

For new GPU experiments, use a Linux machine with Python 3.11, a compatible CUDA-enabled PyTorch installation and the training dependencies. The shell launchers expect a Python environment at .conda-env. Install the additional folding programs in the paths used by the scripts.

```sh
python3.11 -m venv .conda-env
.conda-env/bin/python -m pip install -r requirements-training.txt
```

- CParty is expected at tools/CParty/build/CParty. RNAstructure executables and energy tables belong under .tools-env/bin and .tools-env/share/rnastructure/data_tables. The optional CONTRAfold baseline uses .tools-env/bin/contrafold.
- The older hierarchical folding experiments also use tools/Iterative-HFold and tools/Spark/build/Spark. The optional BPfold comparison requires the BPfold command and released checkpoints under external/bpfold/model_predict.
- The source of the UFold copy is [uci-cbcl/UFold](https://github.com/uci-cbcl/UFold/tree/75bd9acc83826059682dfca9d3659df66b132cd1). The modified data generator handles ambiguous bases and uses floating-point pair matrices. The project trains on real TR0 sequences.
- The data sources include [SPOT-RNA](https://github.com/jaswindersingh2/SPOT-RNA), [UFold](https://github.com/uci-cbcl/UFold), [ArchiveII family splits](https://github.com/marcellszi/dl-rna) and [homology splits](https://github.com/sinc-lab/xvalRNAfolding).

The saved experiments can be reanalyzed with the following commands after the full restore and dependency setup. These commands write to results/analysis. Run them in a separate copy if preserving the original outputs.

```sh
.conda-env/bin/python code/paper_comparison.py
.conda-env/bin/python code/crossfit_report.py
.conda-env/bin/python code/journal_structure.py
.conda-env/bin/python code/bcb_diagnostics.py
```

For new model training, the entry points are code/train_ufold_real.py and code/crossfit_archive.py. The latter creates the 18 inner splits and trains three models per split. Run code/crossfit_features.py after the inner training finishes. The strict outer evaluation uses code/run_strict_archive.sh and needs the original outer models, validation predictions and folding programs. The original queue scripts are included for reference. The CPU reproduction commands in the root README are the tested path for this repository.
