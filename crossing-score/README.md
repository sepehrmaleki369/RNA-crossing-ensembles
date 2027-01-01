# RNA crossing scores

Compare two RNA structures on the same sequence. A base pair may cross in both structures even when the crossing partner changes. This tool reports both kinds of match alongside ordinary base-pair F1.

## Try it

Python 3.10 or later. There are no runtime dependencies. In this directory run

    python3 rna_crossing_score.py '([..).].' '(.[.)..]'
    python3 rna_crossing_score.py --jsonl examples/toy.jsonl
    python3 -m unittest discover -s tests

For the first example both structures contain the pair (0, 4). Its partner changes from (1, 6) to (2, 7). All-pair F1 is 0.5, with one crossing-status match and zero partner matches.

To install the command locally, run `python3 -m pip install .` in a virtual environment. Use `rna-crossing-score --help` to see options. The Python interface works without installation from the same directory.

```python
from rna_crossing_score import score_dbn, score_pairs
result = score_dbn("([..).].", "(.[.)..]")
assert result == score_pairs([(0, 4), (1, 6)], [(0, 4), (2, 7)], length=8)
print(result["partner"]["recall"])  # 0.0
```

## Input and conventions

Each JSON line holds one RNA. Provide a unique string `id`, optional `family`, and aligned `reference` and `prediction`. Use either two dot-bracket strings or two arrays of zero-based pairs with a positive integer `length`. See [three synthetic examples](examples/toy.jsonl). Use `--jsonl -` for standard input.

* Extended dot-bracket accepts dots, (), [], {}, <>, and uppercase/lowercase letter pairs. Each alphabet has its own stack. Supply only structure characters.
* Coordinates are exact. No chemistry, minimum loop length, alignment or nucleotide filtering is inferred. Use identical coordinate systems and preprocessing.
* The parser normalises reversed endpoints. Duplicates, self-pairs, unmatched brackets, out-of-bounds indices and multiple partners are rejected. For predicted contact maps only, use `--allow-shared` or `allow_shared=True`. Shared endpoints do not count as crossings.
* Two pairs cross if their endpoints strictly interleave. For reference T and prediction P, let X return all pairs crossing another pair in its input. The retained count is the size of X(T) intersected with P. Status matches are the intersection of X(T) and X(P). Partner matches are X applied to the intersection of T and P. Each pair counts once regardless of how many partners it has. These counts do not establish whole-pseudoknot recovery.
* Status and partner scores divide by the number of predicted crossing pairs for precision and reference crossing pairs for recall. F1 is twice the match count divided by the sum of those two counts. A zero denominator returns JSON null, except that two empty all-pair sets have all-pair F1 of 1.
* Batch scores pool counts. The separate mean_f1 gives equal weight to each RNA. The family_mean_f1 averages within families and then across them, returning null if a label is missing. Positive RNAs have at least one reference crossing. Nested flags count references with no crossings whose prediction contains one or more. Partner RNAs have at least one partner match.

## Reproduce the ArchiveII omissions

Only the optional paper replay needs external data. Follow the [original instructions](https://github.com/sepehrmaleki369/RNA-crossing-ensembles/tree/v1.1.0) to restore the [primary archive](https://github.com/sepehrmaleki369/RNA-crossing-ensembles/releases/tag/v1.1.0) and provider references. Use its replay environment and a trusted local copy of the restored analysis code.

    python3 replay_omissions.py /path/to/replay/ISMB-2027 reproduced.csv
    diff -u omissions.csv reproduced.csv

The CSV lists the primary pool and nine single omissions in the original tie order. The replay uses named CParty MFE and the original candidate keys. The softcore_rawprob row removes the candidate using the selected soft-constraint weight. For each RNA, the script selects the candidate with highest mean agreement among remaining candidates and separately calls pairs with at least five votes. Removing a candidate changes five of nine to five of eight. The analysis examines sensitivity to pool composition after the original test results were known. It does not retune a selector or provide independent validation. The aggregate file contains no sequences or reference structures.
