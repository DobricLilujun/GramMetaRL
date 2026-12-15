#!/usr/bin/env python3
"""Print the card ids a run can actually use, and why the rest drop out.

`--positives-from source-cue` silently keeps 11 of 81 cards. A shard list built blind therefore looks
like it ran on 34 cards while most shards did nothing. This states the eligibility up front so the
night is planned against real numbers, and the drop reasons are printed so the limit is not forgotten.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)
from grammetarl.validator import TranslationVerifier  # noqa: E402

V = TranslationVerifier(require_applicability=False)
MODE = sys.argv[1] if len(sys.argv) > 1 else "own-pattern"
MIN_POS = int(os.environ.get("MIN_POSITIVES", "5"))

audit = json.load(open(os.path.join(ROOT, "artifacts/audit/relevance_audit_condv4.json")))
live = {r["card"] for r in audit.get("rows", []) if r["verdict"] == "live"}
pool = []
with open(os.path.join(ROOT, "data/external/pairs_en_lb.jsonl")) as fh:
    for line in fh:
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("source") == "techgov_lu_en" and r.get("tgt_ref", "").strip():
            pool.append(r)

reasons = {}
keep = []
for line in open(os.path.join(ROOT, "data/rules/mbg_cards_condv4_reward.jsonl")):
    if not line.strip():
        continue
    c = json.loads(line)
    cid = c["id"]
    pats = []
    for con in c.get("output_constraints") or []:
        if con.get("kind") in ("must_include_regex", "must_include_any_regex",
                               "source_conditional") and not con.get("negate"):
            pats += [v for v in (con.get("values") or []) if v]
            if con.get("value"):
                pats.append(con["value"])
    conds = [con["source_pattern"] for con in (c.get("output_constraints") or [])
             if con.get("kind") in ("source_conditional", "pos_conditional")
             and con.get("source_pattern") and not con.get("negate")]
    npos = 0
    if MODE == "source-cue":
        if conds:
            for r in pool:
                sn = V.normalize_text(r["src"])
                if any((V._pattern_hits(cp, sn, "sentence")[0] or 0) > 0 for cp in conds):
                    npos += 1
                    if npos >= MIN_POS:
                        break
    else:
        for r in pool:
            t = V.normalize_text(r["tgt_ref"])
            if any((V._pattern_hits(p, t, "sentence")[0] or 0) > 0 for p in pats):
                npos += 1
                if npos >= MIN_POS:
                    break
    if cid not in live:
        reasons[cid] = "not relevance-live"
    elif not pats:
        reasons[cid] = "no inclusion pattern"
    elif MODE == "source-cue" and not conds:
        reasons[cid] = "no independent source condition (source-cue mode)"
    elif npos < MIN_POS:
        reasons[cid] = f"only {npos} positives (<{MIN_POS})"
    else:
        keep.append(cid)

from collections import Counter  # noqa: E402
print(f"mode={MODE} eligible={len(keep)}", file=sys.stderr)
for why, n in Counter(reasons.values()).most_common():
    print(f"  dropped: {n:3d}  {why}", file=sys.stderr)
print(",".join(keep))
