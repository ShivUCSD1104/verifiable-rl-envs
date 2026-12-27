"""Summarise the archived run, with a short CPU-only verifier check."""
import gzip
import json
from collections import defaultdict
from random import Random
from statistics import mean

from wallet import ROOT, answer, clean, data, independent, reward


def check_wallet():
    row = data["train"][6]
    cfg = row["cfg"]
    for events, gold in row["fixtures"]:
        assert independent(events, cfg) == list(map(tuple, gold))
    assert reward(answer(cfg), row) == 1
    assert reward(answer([cfg[0], 0, *cfg[2:]]), row) < 1
    assert reward("invalid", row) == 0


def paired(before, after):
    groups = defaultdict(list)
    for x, y in zip(before, after, strict=True):
        assert (x["id"], x["seed"]) == (y["id"], y["seed"])
        groups[x["id"]].append(int(y["exact"]) - int(x["exact"]))
    assert all(len(v) == 4 for v in groups.values())
    diffs = [mean(v) for v in groups.values()]
    rng = Random(606)
    draws = sorted(sum(rng.choices(diffs, k=len(diffs))) / len(diffs)
                   for _ in range(20000))
    return mean(diffs), draws[500], draws[19499]


if __name__ == "__main__":
    check_wallet()
    traces = json.loads(gzip.decompress((ROOT / "traces.json.gz").read_bytes()))
    print("Checkpoint      Practice   Development")
    for label in ("base-0", "dense-32", "dense-64", "priority-32", "priority-64"):
        counts = []
        for split in ("train", "dev"):
            rows = traces[f"{label}-{split}"]
            assert len(rows) == 4 * len(data[split])
            assert all(not x["exact"] or x["reward"] == 1 for x in rows)
            counts.append(f'{sum(x["exact"] for x in rows)}/{len(rows)}')
        print(f"{label:15} {counts[0]:10} {counts[1]}")
    for arm in ("dense", "priority"):
        groups = [traces[f"{arm}-group{i}"] for i in range(1, 65)]
        assert all(len(g["rows"]) == 4 for g in groups)
        for x in groups[0]["rows"]:
            row = data["train"][x["id"]]
            r = reward(clean(x["text"]), row) if x["eos"] else 0
            assert abs(r - x["reward"]) < 1e-9
        print(arm, sum(g["norm"] is not None for g in groups), "updates")
    for a, b in (("base-0", "dense-64"), ("base-0", "priority-64"),
                 ("dense-64", "priority-64")):
        delta, lo, hi = paired(traces[a+"-dev"], traces[b+"-dev"])
        print(f"{b} vs {a}: {delta:+.1%} (95% policy bootstrap {lo:+.1%} to {hi:+.1%})")
