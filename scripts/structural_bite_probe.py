#!/usr/bin/env python3
"""Do the structural cards actually BITE on structural errors?

Certified structural rules have not been violated by a single policy rollout or professional
reference (G36 prints that fact). That leaves one question before the reward path can use them:
if the error EXISTS, does the verifier see it? If yes, a structure-error curriculum (or minimal
negative examples) is a concrete P1 route; if no, the card is a decoration.

Method: take real hypotheses, inject the specific order error each card claims to detect by
MOVEMENT (the lexicon and the vocabulary are untouched, only position), and measure

    bite_rate      fraction of injected errors the card flags violated
    false_bite     fraction of UNPERTURBED professional references the card flags violated
    no_op          perturbations that did not change the text or were already violating

The false_bite rate is the price of using the card at all: every error it invents is a negative
reward on a correct translation.
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grammetarl import poslite as PL  # noqa: E402
from grammetarl.cards import load_cards  # noqa: E402
from grammetarl.validator import TranslationVerifier  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "p3_lite_probe", Path(__file__).resolve().parents[1] / "scripts" / "p3_lite_probe.py")
_probe = importlib.util.module_from_spec(_spec)
sys.modules["p3_lite_probe"] = _probe
_spec.loader.exec_module(_probe)


def perturb(text: str, kind: str) -> tuple[str, bool]:
    """Return (perturbed_text, valid). Movement only: same tokens, different order."""
    toks = PL.split_tokens(text)
    cls = PL.tag_tokens(toks)
    for span in PL.clauses(toks):
        fin = next((i for i in span if PL.is_finite(toks[i]) or cls[i] == "FINITE"), None)
        neg = next((i for i in span if cls[i] == "NEG"), None)
        if kind == "v1_fronting" and fin is not None and fin != span[0] and span[-1] - fin > 1:
            return " ".join(_probe.move(toks, fin, span[0])), True
        if kind == "neg_before_finite" and fin is not None and neg is not None and neg > fin:
            return " ".join(_probe.move(toks, neg, fin)), True
    return text, False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rollout-log", default="artifacts/p1/rollouts_localbase_breadth80.jsonl")
    ap.add_argument("--cards", default="data/rules/mbg_cards_condv4.jsonl")
    ap.add_argument("--rule-ids", default="LB_POS_v1_forbidden,LB_POS_negation_after_finite")
    ap.add_argument("--max-per-rule", type=int, default=300)
    ap.add_argument("--out", default="artifacts/audit/structural_bite_probe.json")
    args = ap.parse_args()

    ids = [r for r in args.rule_ids.split(",") if r.strip()]
    cards = [c for c in load_cards(Path(args.cards)) if c.id in ids]
    v = TranslationVerifier()
    kinds = {"LB_POS_v1_forbidden": "v1_fronting",
             "LB_POS_negation_after_finite": "neg_before_finite"}

    seen: dict[str, tuple[str, str, str]] = {}
    for line in Path(args.rollout_log).read_text("utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        seen[r["prompt_id"]] = (r["src"], r["hyp"], r["tgt_ref"])

    stats = collections.defaultdict(lambda: collections.Counter())
    examples: dict[str, list[dict]] = collections.defaultdict(list)
    for rid in ids:
        kind = kinds[rid]
        card = [c for c in cards if c.id == rid]
        tried = bit = noop = 0
        for pid, (src, hyp, ref) in seen.items():
            if tried >= args.max_per_rule:
                break
            # 1) unperturbed professional reference: the false-bite floor
            r0 = v.verify(src, ref, card).results[0]
            if r0.applicability == "applicable":
                stats[rid]["ref_governed"] += 1
                if r0.verdict == "violated":
                    stats[rid]["ref_violated"] += 1
            # 2) inject the error the card claims to detect, into the model's own hypothesis
            txt, valid = perturb(hyp, kind)
            if not valid:
                noop += 1
                continue
            tried += 1
            r1 = v.verify(src, txt, card).results[0]
            if r1.applicability != "applicable":
                stats[rid]["perturbed_not_applicable"] += 1
                continue
            if r1.verdict == "violated":
                bit += 1
                if len(examples[rid]) < 3:
                    examples[rid].append({"src": src[:90], "before": hyp[:110], "after": txt[:110],
                                          "msg": r1.messages[-1][:150]})
            elif r1.verdict == "unknown":
                stats[rid]["perturbed_instrument_blind"] += 1
        n = max(1, tried)
        stats[rid].update({"perturbations": tried, "bit": bit, "no_op": noop,
                           "bite_rate": round(bit / n, 4),
                           "false_bite_rate": round(stats[rid]["ref_violated"]
                                                    / max(1, stats[rid]["ref_governed"]), 4)})

    out = {"rollout_log": args.rollout_log, "prompts": len(seen),
           "lexicon": PL.LOADED_LEXICON,
           "cards": {rid: dict(stats[rid]) for rid in ids},
           "examples": examples}
    print(f"prompts={len(seen)}  lexicon={PL.LOADED_LEXICON}")
    for rid in ids:
        st = stats[rid]
        print(f"  {rid:30} injected={st['perturbations']:4d} bit={st['bit']:4d} "
              f"bite={st['bite_rate']:.3f}  no-op={st['no_op']:3d}  "
              f"instrument-blind-after-perturbation={st['perturbed_instrument_blind']:3d}  "
              f"false-bite-on-references={st['false_bite_rate']:.3f}")
    for rid, exs in examples.items():
        for e in exs[:2]:
            print(f"    {rid}\n      src {e['src']}\n      was {e['before']}\n      now {e['after']}\n      {e['msg']}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
