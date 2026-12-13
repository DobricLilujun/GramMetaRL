#!/usr/bin/env python
"""Decide, by measurement, which cards the reward path may not load.

Why this file exists. The reward path used to remove four cards citing
"obligation unsatisfiable in SIGMA*" -- a claim from the p6 decidable layer. That layer has since
retracted its own certificates: the count of sound unsatisfiability proofs is zero (scope split,
raw anchors, one data defect: see evidence section 29). A filter whose reason no longer holds is a
filter that will be deleted the next time someone audits it, and the cards it protected come back
with it. So the removal is re-expressed here as a measurement with a named threshold, and the
formal layer is left to do only what it can actually do.

What is measured, in one pass over professional translations:

  * per card, the checks it DECIDES (satisfied or violated) and the share of them that penalise a
    professional human reference. A card that penalises >= --min-rate of the professionals it
    governs, at support >= --min-governed, is a bad actor: whatever it encodes, it is not grammar
    the reference translations obey.
  * penalty-only cards, from the gated artifact: a card that decides >= --min-governed checks and
    penalises every one of them, while the teachability table shows nobody commits the error it
    prohibits. Inside a reward such a term can only subtract.
  * a watch list for the same rate at thin support. Thin is reported, never removed: removing a
    card on two observations is the mistake this repo has already made out loud.

Support floors are not decoration. The een-prohibition card (LB_363a21684c8f) shows rate 1.000 on
ONE governed check in this pool while a different pool certified it at 0.95 over 361 pairs; a
threshold without a floor manufactures removals from noise.

Cards whose pattern-consuming constraint declares no pattern are reported as degenerate
diagnostics, not as removal reasons: the validator now abstains on them, so they no longer cost
anything. That is the difference between fixing a defect and filtering its symptom.

A third removal class comes from a different measurement (`scripts/relevance_audit.py`, evidence
section 31): does the pattern ever match real text? No other axis asks. Agreement, the false-penalty
rate and discrimination are all computed over checks that FIRED, and the decidable layer proves
non-emptiness over a corpus-derived alphabet, not "matches this corpus". Two failure directions, both
reward-relevant:

  * an inert OBLIGATION (an inclusion that can never be satisfied) is a constant that guarantees a
    false penalty on every pair it governs;
  * a toothless GUARD (an exclusion that can never match) can never penalise, so it contributes
    nothing to the reward while still earning a reliability weight - and it earns a HIGH one, because
    a rule that cannot match is 100% precise by construction. LB_20ad587cbb47: 31 decided checks, 0
    violations, weight 0.8857, the top weight among exclusion-only cards.

The rate-based classes above cannot catch either of these by construction: a rule that never fires
penalises nobody.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grammetarl.cards import load_cards, save_cards
from grammetarl.validator import TranslationVerifier

# Constraint kinds that need a pattern to say anything at all.
PATTERN_KINDS = ("must_include_regex", "must_exclude_regex", "must_include_any_regex",
                 "source_conditional", "pos_conditional")
REASON_BAD_ACTOR = "measured bad actor"
REASON_PENALTY_ONLY = "measured penalty-only"
REASON_INERT = "measured inert obligation"
REASON_TOOTHLESS = "measured toothless guard"
VERDICT_NOBODY_ERRS = "verifier-only"
DECIDED = ("satisfied", "violated")
# relevance-audit verdict -> removal class. "live" and "no pattern constraints" are not reasons.
RELEVANCE_CLASSES = {"inert_obligation": REASON_INERT, "toothless_guard": REASON_TOOTHLESS}


def degenerate_constraints(card) -> list[str]:
    """Kinds that consume a pattern but were extracted without one."""
    out = []
    for c in card.output_constraints or []:
        if c.kind not in PATTERN_KINDS:
            continue
        alts = [v for v in (c.values or []) if v] or ([c.value] if c.value else [])
        if not alts:
            out.append(c.kind)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default="data/rules/mbg_cards_condv4.jsonl")
    ap.add_argument("--pairs", default="data/external/pairs_en_lb.jsonl")
    ap.add_argument("--source-filter", default="techgov_lu_en",
                    help="a bad actor is defined against professional human translations")
    ap.add_argument("--rows", type=int, default=4000, help="0 = every pair in the pool")
    ap.add_argument("--min-governed", type=int, default=30,
                    help="support floor: below this a penalty rate is a watch-list entry, not a removal")
    ap.add_argument("--min-rate", type=float, default=0.80)
    ap.add_argument("--gated", default="artifacts/audit/gated_condv4_filtered.json")
    ap.add_argument("--teachability", default="artifacts/audit/rule_teachability_table.json")
    ap.add_argument("--relevance-evidence", default="artifacts/audit/relevance_audit.json",
                    help="scripts/relevance_audit.py output; supplies the non-firing removal classes")
    ap.add_argument("--out", default="artifacts/audit/reward_bad_actors.json")
    ap.add_argument("--write-reward-cards", default="",
                    help="also write the filtered card set here")
    args = ap.parse_args()

    cards = load_cards(args.cards)
    byid = {c.id: c for c in cards}
    rows = [json.loads(l) for l in Path(args.pairs).read_text(encoding="utf-8").splitlines()
            if l.strip() and json.loads(l).get("source") == args.source_filter]
    if args.rows:
        rows = rows[:args.rows]
    if not rows:
        raise SystemExit(f"no pairs with source == {args.source_filter!r} in {args.pairs}")

    v = TranslationVerifier(require_applicability=True)
    stats = {c.id: collections.Counter() for c in cards}
    penalised_by_bad = 0
    removals: dict[str, dict] = {}

    for r in rows:
        res = v.verify(r["src"], r["tgt_ref"], cards).results
        hit = False
        for x in res:
            if x.verdict not in DECIDED:
                # not_applicable / unknown: the card abstained on this pair. Abstention is recorded
                # implicitly (decided stays low); it is never counted as a penalty.
                continue
            s = stats[x.rule_id]
            s["decided"] += 1
            s[x.verdict] += 1
            if x.verdict == "violated":
                hit = True
        if hit:
            penalised_by_bad += 1

    # Removal class 1: measured false penalty at scale, on the production ruler.
    for cid, s in stats.items():
        decided = s["decided"]
        if decided < args.min_governed:
            continue
        rate = s["violated"] / decided
        if rate >= args.min_rate:
            removals.setdefault(cid, {
                "reason": f"{REASON_BAD_ACTOR}: penalises {rate:.1%} of the {decided} professional "
                          f"references it decides in this pool",
                "class": REASON_BAD_ACTOR,
                "evidence": {"pool": args.source_filter, "decided": decided,
                             "violated": s["violated"], "satisfied": s["satisfied"],
                             "penalty_rate": round(rate, 6)},
            })

    # Removal class 2: decides only penalties, and nobody commits the error it prohibits.
    gated_p = {}
    gp = Path(args.gated)
    if gp.exists():
        gated_p = json.loads(gp.read_text("utf-8")).get("per_rule_penalty_load") or {}
    teach = {}
    tp = Path(args.teachability)
    if tp.exists():
        t = json.loads(tp.read_text("utf-8"))
        teach = {k: (v.get("combined") or {}) for k, v in (t.get("rules") or {}).items()}
    for cid, load in gated_p.items():
        decided, rate = load.get("decided", 0), load.get("penalty_rate", 0.0)
        if decided < args.min_governed or rate < args.min_rate:
            continue
        tc = teach.get(cid) or {}
        nobody = VERDICT_NOBODY_ERRS in str((tc.get("verdict") or ""))
        pol, ref = tc.get("policy") or {}, tc.get("reference") or {}
        if not nobody:
            continue
        removals.setdefault(cid, {
            "reason": f"{REASON_PENALTY_ONLY}: penalises {rate:.1%} of the {decided} professional "
                      f"references it decides, and no stored policy hypothesis commits the error "
                      f"({pol.get('violated', '?')}/{pol.get('governed', '?')} policy vs "
                      f"{ref.get('violated', '?')}/{ref.get('governed', '?')} reference)",
            "class": REASON_PENALTY_ONLY,
            "evidence": {"gated_decided": decided, "gated_penalty_rate": rate,
                         "teachability_verdict": tc.get("verdict"),
                         "policy": pol, "reference": ref},
        })

    watch = []

    # Removal class 3: measured non-firing. A pattern that matches nothing in the professional pool
    # is either a guaranteed false penalty (inclusion) or a guaranteed no-op that still carries a
    # reliability weight (exclusion). Neither is visible to the rate-based classes above.
    relp = Path(args.relevance_evidence)
    relevance = {"available": False}
    if relp.exists():
        relevance = {"available": True, "path": str(relp)}
        audit = json.loads(relp.read_text("utf-8"))
        by_card: dict[str, list[dict]] = {}
        for r in audit.get("rows", []):
            by_card.setdefault(r["card"], []).append(r)
        for cid, rs in by_card.items():
            if cid not in byid:
                continue
            bad = [r for r in rs if r.get("verdict") in RELEVANCE_CLASSES]
            if not bad:
                continue
            # An inert obligation and a toothless guard are different harms; quote every offending
            # constraint so the reason string is checkable against the audit artifact.
            cls = RELEVANCE_CLASSES[bad[0]["verdict"]]
            detail = "; ".join(
                f"{r['kind']} {r['patterns']!r} matched {r['targets_matched']}/"
                f"{audit.get('targets')} professional targets "
                f"({'; '.join(r.get('causes') or []) or '?'})" for r in bad)
            removals.setdefault(cid, {
                "reason": f"{cls}: {detail}",
                "class": cls,
                "evidence": {"pool": args.source_filter, "targets": audit.get("targets"),
                             "constraints": [{"kind": r["kind"], "patterns": r["patterns"],
                                              "targets_matched": r["targets_matched"],
                                              "verdict": r["verdict"],
                                              "causes": r.get("causes")} for r in bad]},
            })
    else:
        print(f"NOTE: no relevance evidence at {relp}; the non-firing classes are not applied")

    degenerate = {c.id: kinds for c in cards if (kinds := degenerate_constraints(c))}

    # Watch list comes last so a card removed by ANY class is not also listed as merely watched.
    for cid, s in stats.items():
        if cid in removals or not s["decided"]:
            continue
        rate = s["violated"] / s["decided"]
        if rate >= args.min_rate:
            watch.append({"card": cid, "decided": s["decided"], "violated": s["violated"],
                          "penalty_rate": round(rate, 6),
                          "note": f"support {s['decided']} < floor {args.min_governed}: reported, "
                                  "not removed"})

    kept = [c for c in cards if c.id not in removals]
    out = {
        "pool": args.source_filter,
        "pairs": len(rows),
        "cards_in": len(cards),
        "cards_out": len(kept),
        "thresholds": {"min_governed": args.min_governed, "min_rate": args.min_rate},
        "removed": sorted(removals),
        "removal_evidence": removals,
        "relevance_evidence": relevance,
        "watch_list": sorted(watch, key=lambda w: -w["penalty_rate"]),
        "degenerate_constraint_cards": degenerate,
        "pairs_penalised_by_the_card_set": penalised_by_bad,
        "professional_penalty_rate_unweighted_full_set": penalised_by_bad / len(rows),
        "note": "reasons are measurements with named thresholds. The p6 formal layer's "
                "'obligation unsatisfiable in SIGMA*' claim is NOT a removal reason here: that "
                "layer retracted its certificates (evidence section 29) and reports zero sound "
                "unsatisfiability proofs, so citing it would leave the filter unjustified.",
        "hazard": "do not regenerate this file's semantics from the p6 formal quarantine: that "
                  "filter currently removes zero cards, so pointing the reward loader at it would "
                  "silently restore every card measured here.",
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"pool={args.source_filter} pairs={len(rows)} cards_in={len(cards)} "
          f"floors: governed>={args.min_governed} rate>={args.min_rate}")
    for cid in sorted(removals):
        print(f"  REMOVE {cid:22s} [{removals[cid]['class']}] {removals[cid]['reason']}")
    for w in sorted(watch, key=lambda w: -w["penalty_rate"]):
        print(f"  WATCH  {w['card']:22s} rate {w['penalty_rate']:.3f} on n={w['decided']}")
    print(f"degenerate-constraint cards (abstain, kept): {len(degenerate)}")
    print(f"unweighted card set penalises "
          f"{out['professional_penalty_rate_unweighted_full_set']:.1%} of professional references")
    print(f"cards_out={len(kept)} -> {args.out}")

    if args.write_reward_cards:
        if not removals:
            raise SystemExit("refusing to write a reward card set with zero removals while the "
                             "measurement ran: check the thresholds before overwriting the asset")
        dest = Path(args.write_reward_cards)
        dest.parent.mkdir(parents=True, exist_ok=True)
        save_cards(kept, dest)
        print(f"wrote {len(kept)} cards -> {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
