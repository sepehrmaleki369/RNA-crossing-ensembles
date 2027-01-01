"""Exact RNA crossing metrics. Python and JSON coordinates are zero-based."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean


def parse_dbn(text):
    """Read one extended dot-bracket string. Supports (), [], {}, <> and A/a to Z/z."""
    if not isinstance(text, str) or not text:
        raise ValueError("expected a nonempty dot-bracket string")
    stacks = {s: [] for s in "([{<ABCDEFGHIJKLMNOPQRSTUVWXYZ"}
    left = dict(zip(")]}>abcdefghijklmnopqrstuvwxyz", stacks))
    pairs = set()
    for i, s in enumerate(text):
        if s == ".":
            continue
        if s in stacks:
            stacks[s].append(i)
        elif s in left and stacks[left[s]]:
            pairs.add((stacks[left[s]].pop(), i))
        else:
            raise ValueError(f"invalid or unmatched {s!r} at index {i}")
    if any(stacks.values()):
        raise ValueError("unclosed bracket")
    return pairs


def _pairs(data, length, allow_shared):
    if type(length) is not int or length < 1:
        raise ValueError("length must be a positive integer")
    if not isinstance(data, (list, tuple, set, frozenset)):
        raise ValueError("expected a collection of index pairs")
    pairs = set()
    used = set()
    for p in data:
        if not isinstance(p, (tuple, list)) or len(p) != 2 or any(type(i) is not int for i in p):
            raise ValueError("expected two integer endpoints per pair")
        i, j = sorted(p)
        if not 0 <= i < j < length:
            raise ValueError(f"self pair or coordinate outside 0..{length-1}")
        if (i, j) in pairs:
            raise ValueError("duplicate base pair")
        if not allow_shared and (i in used or j in used):
            raise ValueError("multiple partners at one nucleotide")
        pairs.add((i, j))
        used.update((i, j))
    return pairs


def crossing_pairs(pairs):
    """Return the subset of canonical (i < j) pairs that interleave another pair."""
    ordered = sorted(pairs)
    result = set()
    for a, (i, j) in enumerate(ordered):
        for b in range(a+1, len(ordered)):
            k, l = ordered[b]
            if k >= j:
                break
            if i < k and j < l:
                result.add((i, j))
                result.add((k, l))
    return result


def _metrics(hits, predicted, reference, *, all_pairs=False):
    return dict(matches=hits, predicted=predicted, reference=reference,
                precision=hits / predicted if predicted else None,
                recall=hits / reference if reference else None,
                f1=(2 * hits / (predicted + reference) if predicted + reference
                    else (1.0 if all_pairs else None)))


def score_pairs(reference, prediction, length, *, allow_shared=False):
    """Score one aligned pair of structures. Set allow_shared for predicted contact maps."""
    t = _pairs(reference, length, False)
    p = _pairs(prediction, length, allow_shared)
    tc, pc = crossing_pairs(t), crossing_pairs(p)
    both = t & p
    return dict(all_pairs=_metrics(len(both), len(p), len(t), all_pairs=True),
                status=_metrics(len(tc & pc), len(pc), len(tc)),
                partner=_metrics(len(crossing_pairs(both)), len(pc), len(tc)),
                retained=len(tc & p), nested_flag=bool(pc and not tc))


def score_dbn(reference, prediction):
    """Compare two aligned extended dot-bracket strings."""
    if len(reference) != len(prediction):
        raise ValueError("structures have different lengths")
    return score_pairs(parse_dbn(reference), parse_dbn(prediction), len(reference))


class Summary:
    """Pool counts and track the separate sequence and family means of all-pair F1."""
    def __init__(self):
        self.totals = {k: Counter() for k in ("all_pairs", "status", "partner")}
        self.counts = Counter(rnas=0, positive=0, nested_flags=0, partner_rnas=0, retained=0)
        self.families = {}

    def add(self, result, family=None):
        for key, totals in self.totals.items():
            totals.update({k: result[key][k] for k in ("matches", "predicted", "reference")})
        self.counts.update(rnas=1, positive=int(result["status"]["reference"] > 0),
                           nested_flags=int(result["nested_flag"]), retained=result["retained"],
                           partner_rnas=int(result["partner"]["matches"] > 0))
        self.families.setdefault(family, []).append(result["all_pairs"]["f1"])

    def report(self):
        if not self.families:
            raise ValueError("empty input")
        out = dict(self.counts)
        for key, totals in self.totals.items():
            out[key] = _metrics(totals["matches"], totals["predicted"], totals["reference"],
                                all_pairs=key == "all_pairs")
        out["mean_f1"] = mean(v for vs in self.families.values() for v in vs)
        out["family_mean_f1"] = (None if None in self.families else
                                 mean(mean(vs) for vs in self.families.values()))
        return out


def batch(lines, *, allow_shared=False):
    seen, summary = set(), Summary()
    for i, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("expected a JSON object")
            name, family = row["id"], row.get("family")
            if not isinstance(name, str) or not name.strip() or name in seen:
                raise ValueError("expected a unique nonempty string id")
            if family is not None and (not isinstance(family, str) or not family.strip()):
                raise ValueError("expected a nonempty family name")
            seen.add(name)
            t, p = row["reference"], row["prediction"]
            if isinstance(t, str) and isinstance(p, str):
                if "length" in row and (type(row["length"]) is not int or row["length"] != len(t)):
                    raise ValueError("length disagrees with dot-bracket input")
                result = score_dbn(t, p)
            else:
                result = score_pairs(t, p, row["length"], allow_shared=allow_shared)
            summary.add(result, family)
        except (KeyError, ValueError) as e:
            raise ValueError(f"line {i}: {e}") from e
    return summary.report()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("structures", nargs="*", metavar="DBN", help="reference then prediction")
    parser.add_argument("--jsonl", help="input records, or - for standard input")
    parser.add_argument("--allow-shared", action="store_true", help="allow multiple predicted partners in pair lists")
    args = parser.parse_args()
    try:
        if args.jsonl is not None and not args.structures:
            if args.jsonl == "-":
                result = batch(sys.stdin, allow_shared=args.allow_shared)
            else:
                with Path(args.jsonl).open(encoding="utf-8") as f:
                    result = batch(f, allow_shared=args.allow_shared)
        elif len(args.structures) == 2 and args.jsonl is None and not args.allow_shared:
            result = score_dbn(*args.structures)
        else:
            parser.error("give two dot-bracket strings or --jsonl FILE")
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, OSError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
