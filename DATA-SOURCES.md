# Data sources

Sepehr Maleki and Min Xu prepared the scoring code, feature matrices, predictions,
and derived summaries for the ISMB study. Original sequence and structure records
retain their source terms. The UFold copies include the upstream MIT notice.

| Source | Contents and use |
|---|---|
| [ArchiveII](https://doi.org/10.1261/rna.053694.115) and [family holdouts](https://doi.org/10.1093/bioinformatics/btac415) | 3,865 test RNAs in nine families. Reference structures, filtered sequences, training and evaluation row order, candidate predictions, and the alternative-label comparison. |
| [bpRNA](https://doi.org/10.1093/nar/gky285) and [SPOT-RNA](https://doi.org/10.1038/s41467-019-13395-9) | Original TS0 annotations and filtered reference records for TS0 and VL0. The scored sets contain 1,288 and 1,286 RNAs respectively. VL0 supplies the bpRNA selector training set. |
| [bpRNA-new evaluation](https://doi.org/10.1038/s41467-021-21194-4) | 5,388 filtered test sequences, nested references and candidate scores. |
| [PseudoBase](https://doi.org/10.1093/nar/28.1.201) | 329 crossing-positive RNAs from the original PseudoBase pages, screened for exact overlap with TR0 and VL0. |
| [SPOT-RNA](https://doi.org/10.1038/s41467-019-13395-9) | The 101 PDB test records from TS1 and TS2, with a 48-record unique-partner sensitivity subset. |
| [IPknot](https://doi.org/10.1093/bioinformatics/btr215) and [updated evaluation](https://doi.org/10.1093/bib/bbab395) | Saved predictions from IPknot 1.1.0, ViennaRNA 2.7.2 and GLPK. ArchiveII predictions follow the family and record order in the scoring inputs. |
| [Rfam](https://rfam.org/) | Source of the Rfam records within bpRNA. The original bpRNA annotations also contain CRW, SPR, RNP, tmRNA and SRP records. |


## Obtain the reference files

Create a folder called `sources`. The runner searches its subdirectories. Keep the original filenames and extract the archives before running the analysis.

1. [ArchiveII family splits](https://github.com/marcellszi/dl-rna/releases/download/Data/ct-splits.tar.gz). Extract the `fam-fold` test folders with their CT files. The runner uses 3,865 names and keeps AU, CG and GU pairs in either orientation.
2. [SPOT-RNA datasets](https://github.com/jaswindersingh2/SPOT-RNA#datasets). Download the bpRNA and PDB datasets. Extract the `TS0` and `VL0` ST files, and preserve the `TS1_sequences`, `TS1_labels`, `TS2_sequences` and `TS2_labels` folder names from the PDB archive. The script checks all 1,305 TS0 annotations and evaluates the 1,288 selected TS0 records. The 1,286 selected VL0 records are used in fitting.
3. [UFold test data](https://github.com/uci-cbcl/UFold/blob/75bd9acc83826059682dfca9d3659df66b132cd1/data/Readme.md). Download `bpnew.cPickle` from the linked [provider folder](https://drive.google.com/drive/folders/1Sq7MVgFOshGPlumRE_hpNXadvhJKaryi?usp=sharing). The runner checks its SHA-256 before reading the 5,388 selected records. The same records may also be supplied as individual BPSEQ files.
4. [PseudoBase](https://www.ekevanbatenburg.nl/PKBASE/). Run the command below from the repository root. It downloads the 329 selected pages using the record names in the archive. It skips existing pages and can resume after an interruption.

```sh
python fetch_pseudobase.py /path/to/ISMB-2027-data.zip /path/to/sources
python reproduce.py /path/to/ISMB-2027-data.zip --references /path/to/sources --work replay
```

The archive contains a reference index with the ordered names and SHA-256 digests of each sequence and sorted reference pair list. The runner validates 12,257 records before scoring. The prepared work directory contains the restored input files and should be kept separate from the release archive. The supplied predictions and features come from the study. The original sequence and structure files remain with their providers.

## Additional external evaluation

Download [Rfam 15.1 seed alignments](https://ftp.ebi.ac.uk/pub/databases/Rfam/15.1/Rfam.seed.gz) into the same source folder. Retain the compressed file. The runner validates the file digest, rebuilds the 302 projected labels from the ordered manifest and verifies every sequence hash. These annotations are family consensus projections. The frozen protocol accompanies the predictions in analysis/frozen/.
