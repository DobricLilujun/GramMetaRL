#!/usr/bin/env python3
"""DPO warmup on grammar-defined preference pairs: does the certified structural error become
trainable once the NEGATIVE is manufactured instead of waited for?

The teachability table (evidence 20) says the policy does not commit these errors, so a GRPO group
has no error mass. The pairs from scripts/make_structure_negatives.py are a pairwise objective's
data, not an RL group's: chosen = professional translation the card does not flag, rejected = the
same sentence with the card's error injected by movement.

Design choices that are measurements, not taste:
  * The DPO reference policy is the STARTING policy (the base model, or the SFT warmup adapter when
    --adapter is given). Its log-probabilities are pre-computed ONCE for every pair used, so the
    reference cannot drift with training and no second 12B copy is loaded on a shared card.
  * The headline metric is not the loss but held-out PAIR ACCURACY: after training, does the policy
    rank chosen above rejected more often than the starting policy did? A loss can fall while the
    margin stays put.
  * Sequences over --max-len are dropped and the count is printed: silently truncating would change
    which phenomenon is being trained.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sft_warmup import encode_pair  # noqa: E402


def load_pairs(in_dir: Path, cards: list[str]) -> list[dict]:
    rows = []
    for f in sorted(in_dir.glob("*.jsonl")):
        if cards and f.stem not in cards:
            continue
        rows.extend(json.loads(l) for l in f.read_text("utf-8").splitlines() if l.strip())
    return rows


def split(rows: list[dict], holdout_frac: float, seed: int) -> tuple[list[dict], list[dict]]:
    """Split by pair id hash, never by line order or by source: chosen and rejected of one pair must
    stay on the same side, and so must pairs sharing a source."""
    train: list[dict] = []
    hold: list[dict] = []
    seen_src: set[str] = set()
    for r in rows:
        h = int(hashlib.sha1(f"{seed}:{r['id']}".encode()).hexdigest()[:8], 16)
        if r["src"] in seen_src:
            hold.append(r)          # same source as an earlier row: keep it out of train
            continue
        seen_src.add(r["src"])
        (hold if (h % 1000) < int(holdout_frac * 1000) else train).append(r)
    random.Random(seed).shuffle(train)
    return train, hold


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs-dir", default="data/processed/grammar_pairs")
    ap.add_argument("--cards", default="", help="comma list of card ids (default: all present)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default="", help="start from this LoRA adapter (e.g. SFT warmup)")
    ap.add_argument("--out-dir", default="artifacts/dpo/gemma3_12b_grammar_pairs")
    ap.add_argument("--metrics", default="")
    ap.add_argument("--holdout-frac", type=float, default=0.15)
    ap.add_argument("--max-pairs", type=int, default=800)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--batch-size", type=int, default=2, help="pairs per gradient step")
    ap.add_argument("--grad-accum", type=int, default=8, help="gradient steps per optimiser step")
    ap.add_argument("--max-len", type=int, default=192)
    ap.add_argument("--warmup-steps", type=int, default=10)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--seed", type=int, default=0)
    ap.set_defaults(grad_checkpoint=True)
    ap.add_argument("--no-grad-checkpoint", dest="grad_checkpoint", action="store_false")
    args = ap.parse_args()

    import torch
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cards = [c for c in args.cards.split(",") if c.strip()]
    rows = load_pairs(Path(args.pairs_dir), cards)
    if not rows:
        raise SystemExit(f"no pairs under {args.pairs_dir} for cards={cards}; run "
                         f"scripts/make_structure_negatives.py first")
    train_raw, hold_raw = split(rows, args.holdout_frac, args.seed)
    train_raw = train_raw[: args.max_pairs]
    print(f"pairs total={len(rows)} train={len(train_raw)} holdout={len(hold_raw)}")

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def enc(pair: dict):
        try:
            c = encode_pair(tok, pair["src"], pair["chosen"])
            r = encode_pair(tok, pair["src"], pair["rejected"])
        except ValueError:
            return None
        if len(c[0]) > args.max_len or len(r[0]) > args.max_len:
            return None
        return (pair["id"], c, r)

    train_enc = [e for e in map(enc, train_raw) if e]
    hold_enc = [e for e in map(enc, hold_raw) if e]
    dropped = len(train_raw) + len(hold_raw) - len(train_enc) - len(hold_enc)
    print(f"encoded train={len(train_enc)} holdout={len(hold_enc)} dropped={dropped} "
          f"(over max_len {args.max_len} or template mismatch)")
    if not train_enc or not hold_enc:
        raise SystemExit("nothing trainable after length filtering")

    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                                device_map=args.device)
    if args.adapter:
        model = PeftModel.from_pretrained(base, args.adapter, is_trainable=True)
    else:
        model = get_peft_model(base, LoraConfig(task_type=TaskType.CAUSAL_LM, r=16, lora_alpha=32,
                                                target_modules="all-linear", lora_dropout=0.05,
                                                bias="none"))
    if args.grad_checkpoint:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    params = [p for _, p in model.named_parameters() if p.requires_grad]
    print(f"start={'adapter ' + args.adapter if args.adapter else 'fresh LoRA r16'} "
          f"trainable tensors={len(params)}")

    dev = next(model.parameters()).device

    def seq_logp(ids: list[int], labels: list[int], want_grad: bool) -> torch.Tensor:
        """Sum log p(completion token | prompt + previous completion tokens)."""
        x = torch.tensor([ids], device=dev)
        y = torch.tensor([labels], device=dev)
        ctx = torch.enable_grad() if want_grad else torch.no_grad()
        with ctx:
            logits = model(input_ids=x, attention_mask=torch.ones_like(x)).logits
        lp = torch.log_softmax(logits[:, :-1, :].float(), dim=-1)
        tgt = y[:, 1:]
        keep = tgt != -100
        val = torch.gather(lp, -1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        return val[:, keep[0]].sum()

    # reference = the starting policy, scored once so it cannot drift during training
    print("scoring the STARTING policy (this is the DPO reference) ...")
    model.eval()
    ref: dict[str, tuple[float, float]] = {}
    with torch.no_grad():
        for group in (train_enc, hold_enc):
            for pid, c, r in group:
                ref[pid] = (seq_logp(*c, want_grad=False).item(),
                            seq_logp(*r, want_grad=False).item())
    hold_margin = [ref[pid][0] - ref[pid][1] for pid, _, _ in hold_enc]
    ref_acc = sum(1 for m in hold_margin if m > 0) / len(hold_margin)
    ref_mean = sum(hold_margin) / len(hold_margin)
    print(f"  reference: pair accuracy={ref_acc:.3f}  mean margin={ref_mean:+.3f}")

    opt = torch.optim.AdamW(params, lr=args.lr)
    per_opt = args.batch_size * args.grad_accum
    n_steps = max(1, int(len(train_enc) * args.epochs / per_opt))
    print(f"DPO steps={n_steps} (pairs={len(train_enc)} epochs={args.epochs} "
          f"batch={args.batch_size} accum={args.grad_accum}) beta={args.beta} lr={args.lr}")
    opt.zero_grad(set_to_none=True)
    losses: list[float] = []
    step = 0
    grad_steps = 0
    epochs = int(math.ceil(args.epochs))
    for ep in range(epochs):
        model.train()
        order = list(train_enc)
        random.Random(args.seed + ep).shuffle(order)
        for i in range(0, len(order), args.batch_size):
            chunk = order[i:i + args.batch_size]
            tot = None
            for pid, c, r in chunk:
                pc = seq_logp(*c, want_grad=True)
                pr = seq_logp(*r, want_grad=True)
                rc, rr = ref[pid]
                diff = args.beta * ((pc - rc) - (pr - rr))
                loss = -torch.nn.functional.logsigmoid(diff) / len(chunk)
                tot = loss if tot is None else tot + loss
            float(tot.detach().sum())
            tot.sum().backward()
            grad_steps += 1
            if grad_steps % args.grad_accum == 0:
                lr = args.lr * min(1.0, (step + 1) / max(1, args.warmup_steps))
                for g in opt.param_groups:
                    g["lr"] = lr
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                losses.append(float(tot.detach().sum().item()))
                if step % 5 == 0 or step == n_steps:
                    print(f"  optimiser step {step}/{n_steps} loss={losses[-1]:.4f}")
            if step >= n_steps:
                break
        if step >= n_steps:
            break

    print("scoring the TRAINED policy on the same holdout pairs ...")
    model.eval()
    new_margin = []
    with torch.no_grad():
        for pid, c, r in hold_enc:
            new_margin.append(seq_logp(*c, want_grad=False).item()
                              - seq_logp(*r, want_grad=False).item())
    new_acc = sum(1 for m in new_margin if m > 0) / len(new_margin)
    new_mean = sum(new_margin) / len(new_margin)
    improved = sum(1 for a, b in zip(hold_margin, new_margin) if b > a) / len(new_margin)
    print(f"PAIR ACCURACY {ref_acc:.3f} -> {new_acc:.3f} | mean margin {ref_mean:+.3f} -> "
          f"{new_mean:+.3f} | margin improved on {improved:.3f} of holdout pairs")

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out_dir)
    out = Path(args.metrics) if args.metrics else (Path(args.out_dir).parent
                                                   / f"{Path(args.out_dir).name}_metrics.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "pairs_dir": args.pairs_dir, "cards": cards or "all", "base_model": args.model,
        "start_adapter": args.adapter or None, "beta": args.beta, "lr": args.lr,
        "epochs": args.epochs, "optimiser_steps": step, "max_len": args.max_len, "seed": args.seed,
        "pairs_total": len(rows), "pairs_train": len(train_enc), "pairs_holdout": len(hold_enc),
        "dropped_over_max_len": dropped,
        "reference_pair_accuracy": round(ref_acc, 4), "trained_pair_accuracy": round(new_acc, 4),
        "reference_mean_margin": round(ref_mean, 4), "trained_mean_margin": round(new_mean, 4),
        "margin_improved_rate": round(improved, 4), "loss_trace_tail": losses[-12:],
        "note": ("rejected sides are verifier-flagged by construction; for exclusion cards the chosen "
                 "side is only 'not flagged' (one-sided evidence), so the pair is certified by the "
                 "CONTRAST. This is a PAIRWISE objective, not a GRPO group: an injected negative is "
                 "not a sample from the policy (limitation 29)."),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"adapter -> {args.out_dir}\nmetrics -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
