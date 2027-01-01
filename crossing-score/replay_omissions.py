"""Recompute the ArchiveII candidate omissions from a restored v1.1.0 replay."""
import argparse
import csv
import json
import sys
from pathlib import Path
from rna_crossing_score import Summary, score_pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="restored ISMB-2027 directory")
    parser.add_argument("output", type=Path, help="output CSV")
    args = parser.parse_args()
    root, target = args.root.resolve(), args.output.resolve()
    sys.path.insert(0, str(root / "analysis"))
    from rnacore import CANDS, consensus_pick, load, majority_vote
    cp = json.loads((root / "data/cparty_mfe.json").read_text())
    stats = {(omit, rule): Summary() for omit in [None]+CANDS for rule in ("consensus","majority")}
    seen = set()
    for row in load():
        name, family = row["name"], row["family"]
        if name in seen:
            raise ValueError("repeated RNA identifier")
        seen.add(name)
        c = row["cands"]
        c["cparty_noinput"] = set(map(tuple, cp[name]["pairs"]))
        cache = {}
        for omit in [None]+CANDS:
            keys = [key for key in CANDS if key != omit]
            winner = consensus_pick(c, keys)[0]
            for method, pred in (("consensus", c[winner]), ("majority", majority_vote(c, keys))):
                signature = frozenset(pred)
                if signature not in cache:
                    cache[signature] = score_pairs(row["truth"], pred, len(row["seq"]), allow_shared=True)
                stats[omit,method].add(cache[signature], family)
    rows = []
    for (omit, rule), summary in stats.items():
        result = summary.report()
        if (result["rnas"], result["positive"], result["status"]["reference"], len(summary.families)) != (3865,1008,38377,9):
            raise ValueError("unexpected ArchiveII population")
        rows.append(dict(omitted=omit or "none", rule=rule, pool=9-int(omit is not None),
                         family_f1=f"{result['family_mean_f1']:.8f}", retained=result["retained"],
                         predicted_crossing=result["status"]["predicted"],
                         status=result["status"]["matches"], partner=result["partner"]["matches"],
                         partner_rnas=result["partner_rnas"], nested_flags=result["nested_flags"]))
    with target.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
