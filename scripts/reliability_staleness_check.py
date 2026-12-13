#!/usr/bin/env python3
"""Is a reliability table still true of the verifier that runs?

Why this exists. A reliability weight is a measurement, and this repo has now twice been burned by
weights that were true of an OLDER verifier:

  * `LB_20ad587cbb47` carried weight 0.8857 (31 checks, 0 violations, agreement 1.0). Measured with the
    current verifier over the full 8,972-pair pool it decides **zero** checks: its exclusion pattern
    matches nothing, and an absence that cannot fail no longer certifies `satisfied`. The weight was
    earned under semantics that no longer exist.
  * `LB_POS_v1_forbidden` carried weight 0.9838 from `agreement_via_verifier = 0.993` over 11,981 pairs.
    With the one-sided-evidence fix the same card decides 79 checks and violates **79/79**: weight 0.
    Its stale 0.99 was the single largest positive weight in the table, on a card later removed as a
    measured bad actor.

So the invariant to check is not "is the weight sensible" but "can this table be reproduced right now".
Re-derive each positive-weight rule's agreement with the CURRENT verifier on a bounded sample and compare.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from grammetarl.cards import load_cards
from grammetarl.validator import TranslationVerifier

CARDINAL = "professional references (tgt_ref) of the CC0 pool"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reliability", default="data/rules/reliability_condv4.json")
    ap.add_argument("--cards", default="data/rules/mbg_cards_condv4.jsonl")
    ap.add_argument("--pairs", default="data/external/pairs_en_lb.jsonl")
    ap.add_argument("--source-filter", default="techgov_lu_en")
    ap.add_argument("--rows", type=int, default=2000,
                    help="pairs to re-derive on; keep it bounded - the point is staleness, not a new "
                         "canonical measurement")
    ap.add_argument("--tolerance", type=float, default=0.15,
                    help="a rule whose re-derived weight differs by more than this is STALE")
    ap.add_argument("--min-recheck-n", type=int, default=50,
                    help="below this many decided checks in the re-derivation, a weight difference is "
                         "sampling noise, not staleness, so it is reported but not failed on")
    ap.add_argument("--min-applicable", type=int, default=30,
                    help="a positive weight earned on fewer decided checks than this is thin evidence")
    ap.add_argument("--out", default="artifacts/audit/reliability_staleness.json")
    args = ap.parse_args()

    table = json.loads(Path(args.reliability).read_text("utf-8"))
    rules = table["rules"]
    positive = {cid: r for cid, r in rules.items() if (r.get("weight") or 0) > 0}
    cards = {c.id: c for c in load_cards(args.cards)}

    eligible = []
    for line in Path(args.pairs).read_text("utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("source") != args.source_filter or not r.get("tgt_ref", "").strip():
            continue
        eligible.append(r)
    # STRIDE, never a prefix. The pool is ordered by provenance, so taking the first N pairs compares a
    # full-pool table against a topic-biased subsample and manufactures disagreement: `LB_946a24dd25d6`
    # measured 0.39 over the pool and 0.12 over the first 2,000 pairs. A strided sample is an unbiased
    # estimator, which is the only kind a deviation can be blamed on.
    if args.rows and len(eligible) > args.rows:
        stride = round(len(eligible) / args.rows) or 1
        rows = eligible[::stride]
    else:
        rows = eligible

    wanted = sorted(set(positive) & set(cards))
    v = TranslationVerifier()
    stats = collections.defaultdict(lambda: {"applicable": 0, "satisfied": 0, "violated": 0})
    for r in rows:
        # verify() returns a VerificationReport, not a list (a repeated tripwire in this repo: the
        # per-rule results live on `.results`).
        for res in v.verify(r["src"], r["tgt_ref"], [cards[c] for c in wanted]).results:
            if res.verdict in ("satisfied", "violated"):
                s = stats[res.rule_id]
                s["applicable"] += 1
                s[res.verdict] += 1

    # The artifact must say WHICH verifier it re-derived against, or a gate that reads it can be fooled
    # by its own age: change the verifier, keep the JSON, and the gate still says "reproducible".
    import hashlib
    import inspect
    from grammetarl import validator as validator_mod
    vsrc = Path(inspect.getfile(validator_mod)).read_bytes()

    out = {"reliability": args.reliability, "validator_sha256": hashlib.sha256(vsrc).hexdigest()[:16],
           "table_source_audit": table.get("source_audit"),
           "rederived_on": CARDINAL, "rows": len(rows), "cards": len(wanted),
           "tolerance": args.tolerance, "min_applicable": args.min_applicable,
           "rules": {}, "stale": [], "thin_support": [], "silent_now": []}
    for cid, r in sorted(positive.items(), key=lambda kv: -kv[1]["weight"]):
        st = stats.get(cid, {"applicable": 0, "satisfied": 0, "violated": 0})
        n = st["applicable"]
        new_w = max(0.0, min(1.0, 2.0 * (st["satisfied"] / n if n else 0.5) - 1.0))
        delta = abs(new_w - r["weight"])
        checkable = n >= args.min_recheck_n
        entry = {"table_weight": r["weight"], "table_applicable": r.get("applicable"),
                 "now_applicable": n, "now_satisfied": st["satisfied"],
                 "rederived_weight": (round(new_w, 4) if checkable else None),
                 "abs_delta": (round(delta, 4) if checkable else None),
                 "recheck_is_informative": checkable,
                 "stale": (n == 0) or (checkable and delta > args.tolerance),
                 "decides_nothing_now": n == 0}
        out["rules"][cid] = entry
        if entry["stale"]:
            out["stale"].append(cid)
        if n < args.min_applicable:
            out["thin_support"].append(cid)
        if n == 0:
            out["silent_now"].append(cid)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), "utf-8")

    print(f"table={args.reliability}  positive-weight rules={len(positive)}  "
          f"re-derived on {len(rows)} pairs")
    print(f"  STALE (decides nothing now, or |delta|>{args.tolerance} at n>={args.min_recheck_n}): "
          f"{len(out['stale'])} {out['stale'][:8]}")
    out["min_recheck_n"] = args.min_recheck_n
    print(f"  decides NOTHING under the current verifier: {len(out['silent_now'])} {out['silent_now']}")
    print(f"  positive weight on <{args.min_applicable} decided checks: {len(out['thin_support'])} "
          f"{out['thin_support'][:8]}")
    for cid in out["stale"][:12]:
        e = out["rules"][cid]
        print(f"    {cid:24s} weight {e['table_weight']:.4f} (n={e['table_applicable']}) "
              f"-> re-derived {e['rederived_weight']:.4f} (n={e['now_applicable']})")
    ok = not out["stale"]
    print(f"-> {args.out}   {'table is reproducible' if ok else 'TABLE IS STALE'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
