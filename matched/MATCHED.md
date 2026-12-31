## Matched family and sequence controls

[Download the v1.2.0 matched archive](https://github.com/sepehrmaleki369/RNA-crossing-ensembles/releases/download/v1.2.0/ISMB-2027-matched.zip). This self-contained supplement reproduces Tables S15 and S16 from the derived numeric matrices. The [v1.1.0 data archive](https://github.com/sepehrmaleki369/RNA-crossing-ensembles/releases/download/v1.1.0/ISMB-2027-data.zip) remains the input for the main replay.

Use Python 3.13 and NumPy 2.4.3. Run these commands in the extracted matched folder.

```sh
shasum -a 256 -c SHA256SUMS
python3 replay_matched.py
```

The script refits ridge independently for each candidate with five and eight features. It verifies the 72 split counts, checks that both arms share the outer predictions and weights, verifies all saved choices and reports the paired family differences in `verified_matched.json`. A separate contrast compares family grouping with ordinary consensus. Both intervals use 10,000 paired family resamples and seed 20261230.

The two arms differ in the composition of the inner training data. Four sequence splits per outer family match the corresponding family splits in training, validation and fitting counts. Each of the nine outer families is held out once. Twelve pilot family splits were reused. The remaining 60 runs used one seed per split. The comparison concerns the reduced selectors only.

Each archive matrix contains numeric features in order of log length, GC fraction, committee agreement, pairs per nucleotide, candidate agreement, UFold score dispersion, expected F1 and expected precision. Arrays also include the candidate ordering, training weights, F1 targets, fitting IDs and test IDs. This CPU replay begins at the matrix stage. It excludes the original RNA sequences, reference files and neural checkpoints. See the main repository for the primary analysis.
