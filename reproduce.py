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
    "analysis/cache_inputs.py", "analysis/cross_benchmark.py",
    "analysis/mfe_sensitivity.py", "analysis/mfe_controls.py",
    "analysis/selectors/mfe_refit.py", "analysis/selectors/complete_selectors.py",
    "analysis/uniform.py", "analysis/uniform_sweep.py",
    "analysis/f_inversion2.py", "analysis/f_figures.py", "analysis/partner_comparison.py",
    "analysis/frozen_beta.py", "ufold_sensitivity/compare.py",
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
        from analysis.frozen_inputs import restore_frozen
        restore_frozen(data / 'analysis/frozen', args.references.resolve())
    if args.verify_only:
        return
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")
    # Remove archived copies so a missing replay output cannot pass the check.
    expected = {}
    for line in (ROOT / 'expected.sha256').read_text().splitlines():
        digest, path = line.split('  ', 1)
        target = data / path
        assert target.is_relative_to(data/'out') and '..' not in Path(path).parts
        expected[target] = digest
        target.unlink(missing_ok=True)
    for script in STEPS:
        print("Running", script, flush=True)
        subprocess.run([sys.executable, script], cwd=data, env=env, check=True)
    for path, digest in expected.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Replay output differs from the tested release: {path.name}. Check versions and platform.")
    print("Verified",len(expected),"outputs. See out/uniform.json and out/all_selectors/summary.json.")


if __name__ == "__main__":
    main()
