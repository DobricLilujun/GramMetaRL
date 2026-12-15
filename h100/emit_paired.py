#!/usr/bin/env python3
"""Validate complete paired shards and atomically export line-oriented evidence."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ids", required=True)
    p.add_argument("--rollouts", required=True, type=int)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("shards", nargs="+", type=Path)
    args = p.parse_args()
    expected = args.ids.split(",")
    rows = {}
    identity = None
    for path in args.shards:
        run = json.loads(path.read_text(encoding="utf-8"))
        info = {k: run[k] for k in ("model", "rollouts", "temperature", "protocol")}
        if identity is None:
            identity = info
        if (info != identity or info["rollouts"] != args.rollouts
                or not info["protocol"]["paired_positives"] or not run["rows"]):
            p.error(f"mismatched protocol or empty shard: {path}")
        for row in run["rows"]:
            cid = row["card"]
            if (cid in rows or len(row["programs"]) != args.rollouts
                    or not row["has_heldout"] or not row["minimals_n"] or not row["source_positives_n"]):
                p.error(f"repeated or incomplete card {cid} in {path}")
            rows[cid] = row
    if not expected or len(expected) != len(rows) or set(expected) != set(rows):
        p.error(f"wrong card set (expected {expected}, got {sorted(rows)})")

    records = []
    totals = Counter()
    for cid in expected:
        row = rows[cid]
        counts = Counter()
        for slot, program in enumerate(row["programs"], 1):
            source = program.get("source_score")
            if source is None and (program.get("pattern") or program.get("ok")):
                p.error(f"paired candidate missing source score: {cid}/{slot}")
            a = bool(program.get("admitted"))
            b = bool(source and source.get("admitted"))
            key = "both" if a and b else "own_only" if a else "source_only" if b else "neither"
            counts[key] += 1
            records.append({"type": "candidate", "card": cid, "slot": slot, "transition": key,
                            "candidate": program})
        a, b = counts["own_only"] + counts["both"], counts["source_only"] + counts["both"]
        own_pairs, source_pairs = a * (args.rollouts - a), b * (args.rollouts - b)
        card = {"type": "card", "card": cid, "prompt_sha1": row["prompt_sha1"],
                "source_positives_n": row["source_positives_n"], "own_heldout_n": row["heldout_n"],
                "shared_negatives_n": row["minimals_n"], "admission_transitions": dict(counts),
                "own_admitted": a, "source_admitted": b, "decisive_pairs_own": own_pairs,
                "decisive_pairs_source": source_pairs}
        records.append(card)
        totals.update(counts)
        totals.update({"own_admitted": a, "source_admitted": b,
                       "cards_spread_own": int(own_pairs > 0), "cards_spread_source": int(source_pairs > 0),
                       "decisive_pairs_own": own_pairs, "decisive_pairs_source": source_pairs})
    fingerprint = hashlib.sha256(json.dumps(
        [(k, rows[k]["prompt_sha1"]) for k in sorted(rows)]).encode()).hexdigest()
    config = args.out.parent / "run_config.txt"
    summary = {"type": "summary", "run": "p63_paired_positive_axes", **identity,
               "cards": len(rows), "candidate_slots": len(rows) * args.rollouts, "card_ids": expected,
               "prompt_fingerprint": fingerprint, "counts": dict(totals),
               "run_config": config.read_text().splitlines() if config.exists() else [],
               "limitation": "Matched candidates; the positive protocols differ and thresholds are not equivalent. "
                             "Source-cue witnesses are proxies, shared negatives come from the old pattern, "
                             "and this is not semantic accuracy, Lean certification, or training."}
    tmp = args.out.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as fp:
        for record in [summary, *records]:
            fp.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(args.out)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
