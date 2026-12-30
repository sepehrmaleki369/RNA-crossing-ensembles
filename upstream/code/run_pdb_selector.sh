#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
exec bash code/run_transfer.sh pdb PDB_TS1 PDB_TS2
