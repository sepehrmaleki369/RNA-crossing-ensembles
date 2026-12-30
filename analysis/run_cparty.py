"""Run the documented minimum-free-energy output with the original sampling settings."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json, re, subprocess, sys

ROOT = Path(__file__).resolve().parent
TOOL = Path(sys.argv[1]).resolve()
OUT = ROOT / "predictions"
OUT.mkdir(exist_ok=True)

def run(record):
    dest = OUT / (record["name"] + ".json")
    if dest.exists():
        return
    seq = record["seq"]
    command = [str(TOOL / "build/CParty"), "--noPS", "-s", "1000", seq]
    result = subprocess.run(command, cwd=TOOL, capture_output=True, text=True,
                            timeout=1200, check=True)
    lines = result.stdout.splitlines()
    if len(lines) < 3 or lines[0] != seq:
        raise ValueError("Missing sequence or MFE record")
    match = re.fullmatch(r"([.()\[\]{}<>]+)\s+\(\s*([-+\d.eE]+)\s*\)(?:\s+.*)?", lines[2])
    if not match or len(match[1]) != len(seq):
        raise ValueError("Invalid MFE line: " + lines[2][:90])
    stacks = {c: [] for c in "([{<"}
    closes = dict(zip(")]}>", stacks))
    pairs = []
    for i, c in enumerate(match[1]):
        if c in stacks:
            stacks[c].append(i)
        elif c in closes:
            pairs.append([stacks[closes[c]].pop(), i])
    if any(stacks.values()):
        raise ValueError("Unbalanced brackets")
    data = dict(name=record["name"], structure=match[1], energy=float(match[2]), pairs=sorted(pairs))
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(dest)

def checked(record):
    try:
        run(record)
    except (ValueError, IndexError, subprocess.SubprocessError) as error:
        print("FAIL", record["name"], str(error)[:160], flush=True)
        return False
    return True

if __name__ == "__main__":
    records = json.loads((ROOT / "inputs.json").read_text())
    assert len(records) == len({row["name"] for row in records}) == 3865
    with ThreadPoolExecutor(max_workers=3) as pool:
        ok = 0
        for i, success in enumerate(pool.map(checked, records), 1):
            ok += success
            if i % 50 == 0 or i == len(records):
                print(i, ok, flush=True)
    assert ok == len(records)
    aggregate = {r["name"]: json.loads((OUT / (r["name"] + ".json")).read_text()) for r in records}
    (OUT / "cparty_mfe.json").write_text(json.dumps(aggregate))
