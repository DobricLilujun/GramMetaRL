#!/usr/bin/env python3
"""Placebo control for the pairwise route: does the policy separate a GRAMMATICAL negative from a
meaningless word-order scramble equally well?

The DPO smoke came back with reference pair accuracy 0.999 and mean margin +22 nats: the policy
already rejects the injected V1 error by a wide margin, so a pairwise objective has no headroom.
Before concluding "the model knows this grammar", the confound must be removed. A likelihood margin
over a moved word is ALSO what any permutation of the same sentence produces, because scrambling
word order destroys the language model's fluency regardless of whether the result violates the rule.

So the same forward pass is run over three negative types built from the SAME professional sentence:
  error     the card's error, injected by the shared movement operator (verifier-flagged)
  placebo   a random permutation of the word slots, NOT an error the card describes
  identity  the sentence itself (margin must be ~0; this is the null check for the whole comparison)
If margin(error) ~ margin(placebo), the pairwise signal is generic word-order perplexity, not
grammar, and DPO on these pairs would teach nothing about the rule.

Two stacks are scored so the SFT warmup's contribution is visible: the base model, and the warmup
adapter.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sft_warmup import encode_pair  # noqa: E402

from grammetarl import rewrites as RW  # noqa: E402
from grammetarl.cards import load_cards  # noqa: E402
from grammetarl.poslite import index_map  # noqa: E402
from grammetarl.validator import TranslationVerifier  # noqa: E402


def placebo(text: str, rng: random.Random) -> str:
    """Permute WORD slots: each slot keeps its own punctuation, the words are shuffled. Deliberately
    NOT rule-aware - this is the same surface operation the negative builder performs, minus the
    grammar."""
    orig, norm, _ = index_map(text)
    order = list(range(len(orig)))
    rng.shuffle(order)
    if order == list(range(len(orig))):
        order[0], order[-1] = order[-1], order[0]
    out = []
    for i, t in enumerate(orig):
        keep = "".join(ch for ch in t if ch in ",.;:!?")
        bare = "".join(ch for ch in orig[order[i]] if ch not in ",.;:!?")
        out.append(bare + keep)
    return " ".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs-dir", default="data/processed/grammar_pairs")
    ap.add_argument("--cards", default="LB_POS_v1_forbidden")
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapters", default="", help="comma list; '' = base model (no adapter)")
    ap.add_argument("--sample", type=int, default=300)
    ap.add_argument("--max-len", type=int, default=192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="artifacts/audit/pairwise_placebo_control.json")
    args = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cards = {c.id: c for c in load_cards(Path("data/rules/mbg_cards_condv4.jsonl"))}
    v = TranslationVerifier()
    rng = random.Random(args.seed)
    card_ids = [c for c in args.cards.split(",") if c.strip()]

    rows = []
    for cid in card_ids:
        f = Path(args.pairs_dir) / f"{cid}.jsonl"
        if not f.exists():
            continue
        rs = [json.loads(l) for l in f.read_text("utf-8").splitlines() if l.strip()]
        rows.extend(rs[: args.sample])
    if not rows:
        raise SystemExit("no pairs; run scripts/make_structure_negatives.py")
    print(f"pairs={len(rows)}  kinds=error/placebo/identity")

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    enc_cache: dict[str, tuple] = {}

    def enc(src: str, tgt: str):
        key = src + "\x00" + tgt
        if key in enc_cache:
            return enc_cache[key]
        try:
            e = encode_pair(tok, src, tgt)
        except ValueError:
            return None
        if len(e[0]) > args.max_len:
            return None
        enc_cache[key] = e
        return e

    variants = []
    for r in rows:
        c = enc(r["src"], r["chosen"])
        e = enc(r["src"], r["rejected"])
        plc = placebo(r["chosen"], rng)          # ONE draw: a second call would score a different
        p = enc(r["src"], plc)                   # sentence than the verifier checked
        if not c or not e or not p:
            continue
        card = cards[r["rule_id"]]
        variants.append({
            "id": r["id"], "rule": r["rule_id"], "chosen": c, "error": e, "placebo": p,
            "error_flagged": v.verify(r["src"], r["rejected"], [card]).results[0].verdict,
            "placebo_flagged": v.verify(r["src"], plc, [card]).results[0].verdict,
            "identity_flagged": v.verify(r["src"], r["chosen"], [card]).results[0].verdict,
        })
    print(f"usable pairs={len(variants)}")

    out = {"pairs": len(variants), "max_len": args.max_len, "seed": args.seed, "stacks": {}}

    def score(model):
        dev = next(model.parameters()).device

        def slp(ids, labels):
            x = torch.tensor([ids], device=dev)
            y = torch.tensor([labels], device=dev)
            with torch.no_grad():
                logits = model(input_ids=x, attention_mask=torch.ones_like(x)).logits
            lp = torch.log_softmax(logits[:, :-1, :].float(), dim=-1)
            tgt = y[:, 1:]
            keep = tgt != -100
            val = torch.gather(lp, -1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
            return float(val[:, keep[0]].sum())

        res = {k: [] for k in ("error", "placebo", "identity")}
        for row in variants:
            base_lp = slp(*row["chosen"])
            res["identity"].append(base_lp - slp(*row["chosen"]))  # null check: must be exactly 0
            for kind in ("error", "placebo"):
                res[kind].append(base_lp - slp(*row[kind]))
        return res

    adapter_list = [a.strip() for a in args.adapters.split(",")] if args.adapters else [""]
    for adapter in adapter_list:
        base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                                    device_map=args.device)
        model = PeftModel.from_pretrained(base, adapter) if adapter else base
        model.eval()
        res = score(model)
        label = adapter or "base_no_adapter"
        stats = {}
        for kind, m in res.items():
            stats[kind] = {
                "n": len(m),
                "mean_margin": round(statistics.mean(m), 4),
                "median_margin": round(statistics.median(m), 4),
                "pair_accuracy": round(sum(1 for x in m if x > 0) / len(m), 4),
            }
        flagged = {k: sum(1 for row in variants if row[f"{k}_flagged"] == "violated") / len(variants)
                   for k in ("error", "placebo", "identity")}
        out["stacks"][label] = {"margins": stats, "verifier_flag_rate": flagged}
        print(f"\n[{label}]")
        for kind in ("identity", "placebo", "error"):
            st = stats[kind]
            print(f"  {kind:8} margin mean={st['mean_margin']:+8.3f} median={st['median_margin']:+8.3f}"
                  f" pair_acc={st['pair_accuracy']:.3f}  verifier flags {flagged[kind]*100:5.1f}%")
        d = stats["error"]["mean_margin"] - stats["placebo"]["mean_margin"]
        reading = ("the pairs carry grammar-specific signal" if d > 1.0 else
                   "GENERIC word-order perplexity, not grammar: DPO on these pairs would teach "
                   "fluency, not the rule")
        print(f"  error-minus-placebo margin = {d:+.3f} nats  ({reading})")
        out["stacks"][label]["error_minus_placebo_nats"] = round(d, 4)
        del model, base
        torch.cuda.empty_cache()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
