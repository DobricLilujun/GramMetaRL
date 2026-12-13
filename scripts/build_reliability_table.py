#!/usr/bin/env python3
"""Turn the cached constraint audit into a per-rule reliability table for the reward.

The audit already measures, per card, how often its machine check agrees with professional human
translations on judge-applicable pairs. This makes that measurable prior available to training:
`grammar_reward_weighted` then weights each verdict by how much that rule has earned it, instead of
treating every compiled constraint as an oracle. Re-measuring is free (the judge cache is replayed
with zero model calls), so the table can be regenerated whenever the card set changes.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json

from grammetarl.rewards.reliability import DEFAULT_SHRINKAGE, ReliabilityTable, agreement_probability


def main() -> None:
    ap = argparse.ArgumentParser(description="Build per-rule reliability weights from the audit")
    ap.add_argument("--audit", default="artifacts/audit/precision_mbg_cards_triaged.json")
    ap.add_argument("--out", default="data/rules/reliability.json")
    ap.add_argument("--shrinkage", type=float, default=DEFAULT_SHRINKAGE)
    ap.add_argument("--merge", default="",
                    help="an existing reliability table whose rules are carried over unchanged")
    ap.add_argument("--min-weight-support", type=int, default=30,
                    help="a weight earned on fewer decided checks than this is not evidence; the same "
                         "support floor the certification gate uses")
    ap.add_argument("--relevance", default="artifacts/audit/relevance_audit_condv4.json",
                    help="relevance audit: a card whose pattern-consuming constraints NEVER match "
                         "real text is given weight 0. This is the mirror image of the bad-actor "
                         "filter - that one removes cards that penalise too OFTEN, this one removes "
                         "cards that can never penalise at all, and a never-firing exclusion is 100%% "
                         "precise by construction, so precision weighting alone promotes it")
    ap.add_argument("--no-relevance-gate", action="store_true",
                    help="keep weights for relevance-inert cards (measurement of the old behaviour)")
    ap.add_argument("--from-current-scan", default="artifacts/audit/reward_bad_actors.json",
                    help="cards the regex audit cannot measure (the pos_conditional rules): take their "
                         "decided/satisfied counts from a scan run with the CURRENT verifier")
    ap.add_argument("--extra-measured", default="",
                    help="artifact of the form {cards: {id: {governed, satisfied, ...}}} whose "
                         "agreement was measured against PROFESSIONAL TRANSLATIONS through the "
                         "production verifier rather than against the applicability judge")
    args = ap.parse_args()

    audit = json.loads(Path(args.audit).read_text("utf-8"))
    per_card = audit["per_card"]
    rules: dict[str, dict] = {}
    for cid, st in per_card.items():
        applicable = int(st.get("applicable", 0))
        violated = int(st.get("violated", 0))
        satisfied = int(st.get("satisfied", max(0, applicable - violated)))
        agree = agreement_probability(satisfied, applicable, args.shrinkage)
        weight = max(0.0, min(1.0, 2.0 * agree - 1.0))
        rules[cid] = {
            "applicable": applicable,
            "satisfied": satisfied,
            "violated": violated,
            "raw_agreement": (satisfied / applicable) if applicable else None,
            "agreement": round(agree, 4),
            "weight": round(weight, 4),
        }

    # --- support floor --------------------------------------------------------
    # The same argument the certification gate makes for rules: agreement on a handful of checks is not
    # an estimate. LB_55471d5dc4b4 held weight 0.20 on exactly ONE decided check, which is enough to
    # make a staleness re-check fail and enough to move a weighted reward by a fifth of a point.
    thin = []
    for cid, r in rules.items():
        if r["weight"] > 0.0 and int(r.get("applicable") or 0) < args.min_weight_support:
            thin.append(cid)
            r["weight_before_support_floor"] = r["weight"]
            r["weight"] = 0.0
            r["support_floor"] = f"weight 0: only {r.get('applicable')} decided checks " \
                                 f"(< {args.min_weight_support})"
    if thin:
        print(f"  support floor (>= {args.min_weight_support} decided checks) zeroed {len(thin)} weights: "
              f"{sorted(thin)}")

    # --- relevance gate -------------------------------------------------------
    # Precision weighting cannot see a rule that never fires: every check it decides is a "pass" on an
    # absence it cannot fail, so it is awarded the highest weight in its group. The relevance audit
    # asks the one question no sampled axis asks - does this pattern ever match real text - and any
    # card whose measurable pattern-consuming constraints are ALL inert gets weight 0 here, with the
    # reason recorded in its own row so a reward run prints it.
    relevance: dict[str, str] = {}
    rel_path = Path(args.relevance)
    if rel_path.exists() and not args.no_relevance_gate:
        audit_rel = json.loads(rel_path.read_text("utf-8"))
        by_card: dict[str, set[str]] = {}
        for row in audit_rel.get("rows", []):
            by_card.setdefault(row["card"], set()).add(row["verdict"])
        for cid, verdicts in by_card.items():
            measurable = verdicts - {"not_measured"}
            if measurable and measurable <= {"inert_obligation", "toothless_guard"}:
                relevance[cid] = "+".join(sorted(measurable))
        for cid, why in relevance.items():
            # A card the audit never measured applicability for has no row here; the gate still records
            # it in `relevance_zeroed` so the absence is visible rather than silently skipped.
            if cid not in rules:
                continue
            rules[cid]["relevance"] = why
            if rules[cid]["weight"] > 0.0:
                rules[cid]["weight_before_relevance"] = rules[cid]["weight"]
                rules[cid]["weight"] = 0.0

    if args.merge:
        base = json.loads(Path(args.merge).read_text("utf-8"))
        for cid, r in base.get("rules", {}).items():
            rules.setdefault(cid, r)

    if args.extra_measured:
        extra_raw = json.loads(Path(args.extra_measured).read_text("utf-8"))
        # Two shapes exist in this repo: {"cards": {...}} and a bare card->stats map. Reading only the
        # first made `--extra-measured` a SILENT NO-OP on the bare-map artifact (rule_quality_poslite_
        # merged.json), which is how the pos_conditional rules disappeared from a rebuilt table while
        # the command still exited 0. Accept both, and refuse the flag if it contributed nothing.
        extra = extra_raw.get("cards") if isinstance(extra_raw.get("cards"), dict) else extra_raw
        extra = {k: v for k, v in extra.items() if isinstance(v, dict)}
        if not extra:
            raise SystemExit(
                f"FATAL: --extra-measured {args.extra_measured} yielded no card rows. The artifact "
                "neither has a `cards` object nor is a bare card->stats map; a silently empty merge "
                "would rebuild the table without the pos_conditional rules.")
        print(f"  --extra-measured read {len(extra)} card rows")
        # Two artifact shapes are legitimate and they carry different fields:
        #   * an audit row: {"governed": N, "satisfied": K}
        #   * a three-axis quality-matrix row: {"n_agreement": N, "agreement": p} (its agreement is
        #     already measured against professional translations through the production verifier, which
        #     is exactly the ruler this table wants)
        # Anything else is skipped and counted - silently contributing nothing is the bug this replaces.
        adopted, skipped, gaps_skipped, stale = 0, [], 0, []
        for cid, st in extra.items():
            if "governed" in st:
                applicable = int(st.get("governed", 0))
                satisfied = int(st.get("satisfied", 0))
            elif "n_governed_by_verifier" in st:
                # REFUSED. This is the P3-lite quality artifact's `agreement_via_verifier`, which was
                # measured BEFORE the one-sided-evidence fix: it counted a positional prohibition's
                # vacuous absence as `satisfied` (0.993 over 11,981 pairs). With the verifier that runs
                # now, the same card decides 79 checks and violates 79. Ingesting the old number would
                # hand a penalty-only rule a weight of 0.99. Use `--from-current-scan` instead.
                stale.append(cid)
                continue          # <- without this the refused row fell through and inherited the
                                  #    PREVIOUS iteration's applicable/satisfied, fabricating a weight
                                  #    for a card that was just refused.
            elif "n_agreement" in st:
                applicable = int(st.get("n_agreement", 0))
                satisfied = int(round(float(st.get("agreement") or 0.0) * applicable))
            else:
                skipped.append(cid)
                continue
            violated = max(0, applicable - satisfied)
            agree = agreement_probability(satisfied, applicable, args.shrinkage)
            weight = max(0.0, min(1.0, 2.0 * agree - 1.0))
            if cid in rules:
                # The audit covers this card with the CURRENT verifier over the full pool, which is the
                # better ruler; extra-measured only fills the gaps the audit's regex path cannot reach
                # (the pos_conditional rules). Overriding from here used to silently reintroduce a
                # fit-half number into a full-pool table.
                gaps_skipped += 1
                continue
            rules[cid] = {"applicable": applicable, "satisfied": satisfied, "violated": violated,
                          "raw_agreement": (satisfied / applicable) if applicable else None,
                          "agreement": round(agree, 4), "weight": round(weight, 4),
                          "ruler": "professional_translations_via_production_verifier"}
            if "usable" in st:
                rules[cid]["usable"] = bool(st["usable"])
            adopted += 1
        if stale:
            print(f"    REFUSED {len(stale)} rows whose agreement predates the one-sided-evidence fix "
                  f"(absence used to certify `satisfied`): {sorted(stale)}")
            print("      -> measure them with the current verifier instead: --from-current-scan")
        if gaps_skipped:
            print(f"    {gaps_skipped} extra rows left alone: the audit already measures those cards "
                  "with the current verifier over the full pool")
        if skipped:
            print(f"    skipped {len(skipped)} extra rows with an unrecognised shape "
                  f"(want `governed`/`satisfied` or `n_agreement`/`agreement`): {sorted(skipped)[:5]}")
        if adopted == 0 and not stale:
            raise SystemExit(
                f"FATAL: --extra-measured {args.extra_measured} contributed 0 rows. A silently empty "
                "merge rebuilds the table without the pos_conditional rules.")
        if relevance:
            for cid, why in relevance.items():
                if cid not in rules:
                    continue
                rules[cid]["relevance"] = why
                if rules[cid]["weight"] > 0.0:
                    rules[cid]["weight_before_relevance"] = rules[cid]["weight"]
                    rules[cid]["weight"] = 0.0

    # --- current-verifier counts for cards the regex audit cannot reach -------------------------
    if args.from_current_scan:
        scanp = Path(args.from_current_scan)
        if scanp.exists():
            scan = json.loads(scanp.read_text("utf-8"))
            added = 0
            for cid, ev in (scan.get("removal_evidence") or {}).items():
                e = ev.get("evidence") or {}
                if cid in rules or "decided" not in e:
                    continue
                applicable = int(e.get("decided", 0))
                satisfied = int(e.get("satisfied", 0))
                agree = agreement_probability(satisfied, applicable, args.shrinkage)
                rules[cid] = {"applicable": applicable, "satisfied": satisfied,
                              "violated": int(e.get("violated", applicable - satisfied)),
                              "raw_agreement": (satisfied / applicable) if applicable else None,
                              "agreement": round(agree, 4),
                              "weight": round(max(0.0, min(1.0, 2.0 * agree - 1.0)), 4),
                              "ruler": "professional_translations_via_production_verifier_current",
                              "scan_reason": ev.get("reason", "")[:120]}
                added += 1
            print(f"  --from-current-scan added {added} card rows measured with the running verifier")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source_audit": args.audit,
        "relevance_evidence": (str(rel_path) if relevance or args.no_relevance_gate else None),
        "relevance_gate": (not args.no_relevance_gate) and rel_path.exists(),
        "relevance_zeroed": sorted(relevance),
        "min_weight_support": args.min_weight_support,
        "support_floor_zeroed": sorted(thin),
        "shrinkage": args.shrinkage,
        "n_rules_measured": len(rules),
        "n_rules_weight_gt_0": sum(1 for r in rules.values() if r["weight"] > 0),
        "total_applicable_checks": sum(r["applicable"] for r in rules.values()),
        "total_decided_checks": sum(r["applicable"] for r in rules.values()),
        "rules": rules,
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), "utf-8")

    t = ReliabilityTable.load(out, args.shrinkage)
    print(f"rules={len(t)} with_weight>0={payload['n_rules_weight_gt_0']} -> {out}")
    top = sorted(rules.items(), key=lambda kv: -kv[1]["weight"])[:10]
    for cid, r in top:
        raw = f"{r['raw_agreement']:.2f}" if r["raw_agreement"] is not None else "n/a"
        print(f"  {cid} n={r['applicable']:4d} raw_agree={raw} shrunk={r['agreement']:.2f} weight={r['weight']:.2f}")
    if relevance:
        promoted = [cid for cid, r in rules.items() if r.get("weight_before_relevance")]
        if len(relevance) > len(rules_relevance_rows := [c for c in relevance if c in rules]):
            print(f"    (not in this table, so nothing to zero: "
                  f"{sorted(set(relevance) - set(rules_relevance_rows))})")
        print(f"  relevance-gated to weight 0: {len(relevance)} cards, "
              f"of which {len(promoted)} had a POSITIVE weight under precision alone "
              f"{promoted}")
        for cid in promoted:
            r = rules[cid]
            print(f"    {cid} n={r['applicable']:4d} agree={r['agreement']:.2f} "
                  f"weight {r['weight_before_relevance']:.4f} -> 0.0  ({r['relevance']})")
    zero = [(cid, r) for cid, r in rules.items() if r["weight"] == 0.0]
    print(f"  weight=0 rules (coin-flip or unmeasured): {len(zero)}")


if __name__ == "__main__":
    main()
