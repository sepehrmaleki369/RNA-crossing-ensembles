"""Reproduce ISMB scoring and selector refits from the versioned data bundle."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
STEPS = (
    "analysis/repro.py", "analysis/a_concealment.py", "analysis/a2_inversion.py",
    "analysis/b_sweep.py", "analysis/d_remedy.py", "analysis/c_ts0.py",
    "analysis/e_stats.py", "analysis/g_reviewfix.py", "analysis/i_validity.py",
    "analysis/j_partner.py", "analysis/f_inversion2.py", "analysis/f_figures.py",
    "analysis/selectors/review_analysis.py", "analysis/selectors/robustness.py",
    "analysis/coverage.py", "analysis/holdout_controls.py", "analysis/verify_review.py",
    "analysis/cross_benchmark.py", "analysis/matched_pool.py",
    "analysis/partner_comparison.py", "ufold_sensitivity/compare.py",
)


def verify(root):
    manifest = (root / "SHA256SUMS").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != (ROOT / "manifest.sha256").read_text().strip():
        raise ValueError("The archive does not match this checkout.")
    for line in manifest.decode().splitlines():
        digest, name = line.split("  ", 1)
        with (root / name).open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                raise ValueError(f"Checksum mismatch for {name}")


def prepare(archive, work):
    work.mkdir(parents=True, exist_ok=False)
    with ZipFile(archive) as bundle:
        bundle.extractall(work)
    data = work / "ISMB-2027"
    verify(data)
    for folder in ("analysis", "ufold_sensitivity"):
        for script in (ROOT / folder).rglob("*.py"):
            if "__pycache__" not in script.parts:
                shutil.copy2(script, data / script.relative_to(ROOT))
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--work", type=Path, default=Path("replay"))
    parser.add_argument("--references", type=Path, help="Extracted provider files for the reference-separated archive")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    data = prepare(args.archive, args.work.resolve())
    print("Verified data archive:", data, flush=True)
    if (data / 'reference-index.json').exists():
        if args.references is None:
            if args.verify_only:
                return
            parser.error('Supply the original benchmark files with --references. See DATA-SOURCES.md.')
        from analysis.references import restore
        restore(data, args.references.resolve())
    if args.verify_only:
        return
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")
    for script in STEPS:
        print("Running", script, flush=True)
        subprocess.run([sys.executable, script], cwd=data, env=env, check=True)
    print("Finished. See out/review_checks.json and ufold_sensitivity/results/ufold_optimal.json.")


if __name__ == "__main__":
    main()
