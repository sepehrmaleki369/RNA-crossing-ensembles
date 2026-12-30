#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
.conda-env/bin/python code/make_ext_sets.py
if [ "$#" -eq 0 ]; then set -- EXT_nofam EXT_flamm; fi
exec bash code/run_transfer.sh external "$@"
