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

The release folder contains the ordered reference records in
`analysis/selectors/data/`, bpRNA annotation files in `data/ts0_st/`,
and the frozen input matrices in `analysis/selectors/benchmarks/`.
The `ufold_sensitivity/` folder includes the alternate labels, test splits,
and corresponding predicted and reference pairs.

The original providers’ documentation
describes different terms for constituent datasets. Consult the original
providers for reuse and redistribution permissions.
