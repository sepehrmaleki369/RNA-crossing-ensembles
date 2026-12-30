#!/usr/bin/env bash
# The CT files from supplemental file 2 contain the chain IDs and reference structures.
set -eu
cd "$(dirname "$0")/.."
.conda-env/bin/python code/prep_archive_nofam.py
.conda-env/bin/python -c 'import json; assert len(json.load(open("data_raw/archive_nofam/archive_nofam.json"))["records"]) == 89'
