#!/usr/bin/env python3
"""Pool sharded P6.2b runs into one measurement.

A k=16 run over 34 cards is ~1,600 model calls and takes hours; a SIGKILL at card 17 cost 3 hours once,
so the probe is now run in shards. Pooling is exact rather than approximate because every statistic here
is per card: spread is a property of one card's rollout group, decisive pairs are per card, and the
Wilson interval is over cards. What pooling must NOT do is mix prompt sets, so the merged fingerprint is
recomputed from the per-card prompt digests and compared against any fingerprint passed in.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    hw = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, c - hw), 4), round(min(1.0, c + hw), 4)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("shards", nargs="+", help="artifacts from sharded runs of the SAME protocol")
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect-fingerprint", default="",
                    help="refuse the merge if the recomputed prompt fingerprint differs")
    args = ap.parse_args()

    runs = [json.loads(Path(p).read_text("utf-8")) for p in args.shards]
    base = runs[0]
    # Protocol identity: shards are only poolable if nothing but the card list differs.
    keys = ("model", "rollouts", "temperature", "protocol", "level_mode" if "level_mode" in base else "protocol")
    for r in runs[1:]:
        for k in ("model", "rollouts", "temperature"):
            if r.get(k) != base.get(k):
                raise SystemExit(f"FATAL: shard protocol mismatch on {k}: {r.get(k)} != {base.get(k)}")
        if r.get("protocol") != base.get("protocol"):
            raise SystemExit("FATAL: shard protocol block differs (repair/leak/level settings are not equal)")

    rows = [row for r in runs for row in r["rows"]]
    ids = [row["card"] for row in rows]
    if len(set(ids)) != len(ids):
        dupes = sorted({c for c in ids if ids.count(c) > 1})
        raise SystemExit(f"FATAL: card appears in two shards: {dupes[:5]}")

    fp = hashlib.sha1("\x01".join(f"{row['card']}\x02{row.get('prompt_sha1')}"
                                  for row in sorted(rows, key=lambda x: x["card"]))
                      .encode("utf-8")).hexdigest()[:12]
    if args.expect_fingerprint and fp != args.expect_fingerprint:
        raise SystemExit(f"FATAL: merged prompt fingerprint {fp} != expected {args.expect_fingerprint}")

    n = len(rows)
    kb = sum(1 for r in rows if r["spread_binary"])
    kg = sum(1 for r in rows if r["spread_graded"])
    progs = [p for r in rows for p in r["programs"]]
    out = {
        "model": base["model"], "rollouts": base["rollouts"], "protocol": base["protocol"],
        "shards": args.shards, "cards": n, "prompt_fingerprint": fp,
        "programs_total": len(progs),
        "programs_admitted": sum(1 for p in progs if p.get("admitted")),
        "programs_admitted_first_pass": sum(1 for p in progs if p.get("first_pass_admitted")),
        "model_calls_total": sum(p.get("model_calls", 1) for p in progs),
        "parsable_rate": round(sum(1 for p in progs if p.get("ok")) / max(1, len(progs)), 6),
        "all_rejected_cards": sum(1 for r in rows if r["admitted"] == 0),
        "cards_with_decisive_pairs": sum(1 for r in rows if r["decisive_pairs"]),
        "decisive_pairs": sum(r["decisive_pairs"] for r in rows),
        "nonzero_spread_rate_binary": round(kb / n, 6),
        "nonzero_spread_rate_binary_ci95": wilson(kb, n),
        "nonzero_spread_rate_graded": round(kg / n, 6),
        "nonzero_spread_rate_graded_ci95": wilson(kg, n),
        "examples_axis_pass_rate_first_pass": round(
            sum(1 for p in progs if (p.get("first_pass_example_hit") or 0) >= 1.0) / max(1, len(progs)), 6),
        "examples_axis_pass_rate_after_repair": round(
            sum(1 for p in progs if (p.get("example_hit") or 0) >= 1.0) / max(1, len(progs)), 6),
        "failure_reason_tally": _tally(progs),
        "rows": [{k: v for k, v in r.items() if k != "programs"} for r in sorted(rows, key=lambda x: x["card"])],
        "note": "pooled from shards; spread is per card so pooling is exact",
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False), "utf-8")
    b, cb = out["nonzero_spread_rate_binary"], out["nonzero_spread_rate_binary_ci95"]
    g, cg = out["nonzero_spread_rate_graded"], out["nonzero_spread_rate_graded_ci95"]
    print(f"pooled {len(args.shards)} shards / {n} cards / {out['programs_total']} programs "
          f"(fingerprint {fp})")
    print(f"  admitted {out['programs_admitted']} (first pass {out['programs_admitted_first_pass']}) "
          f"across {n - out['all_rejected_cards']} cards; cards with decisive pairs "
          f"{out['cards_with_decisive_pairs']}; decisive pairs {out['decisive_pairs']}")
    print(f"  binary spread {b:.1%} [{cb[0]:.1%}-{cb[1]:.1%}]   graded {g:.1%} [{cg[0]:.1%}-{cg[1]:.1%}]")
    print(f"  examples axis {out['examples_axis_pass_rate_first_pass']:.3f} -> "
          f"{out['examples_axis_pass_rate_after_repair']:.3f}  in {out['model_calls_total']} calls")
    print(f"-> {args.out}")
    return 0


def _tally(progs: list[dict]) -> dict:
    t: dict[str, int] = {}
    for p in progs:
        why = (p.get("why") or "").split(";")[0].split(" ")[0] or "ok"
        t[why] = t.get(why, 0) + 1
    return dict(sorted(t.items(), key=lambda kv: -kv[1]))


if __name__ == "__main__":
    raise SystemExit(main())
