"""Build an ephemeral, local input cache from the restored, verified references."""
import pickle
from pathlib import Path
from rnacore import load

rows = load()
assert len(rows) == 3865
Path("out").mkdir(exist_ok=True)
Path("out/rnas.pkl").write_bytes(pickle.dumps(rows))
