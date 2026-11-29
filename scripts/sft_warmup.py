#!/usr/bin/env python3
"""SFT warmup on the certified-rule labels, so cue constraints have something to bite.

Why this exists (measured, not stylistic): gemma3:12b is already competent enough that the certified
surface rules are SATURATED - it satisfies them at the professional rate, so within-group advantage
coverage on card-independent prompts is 6.2% and zero for cue rules. Several smaller local models emit
non-Luxembourgish gibberish and score -1.0 on every rollout, which gives zero spread too. The regime where
a cue constraint separates rollouts is one whose errors are grammatical rather than stylistic. This script
builds that regime from the gated labels and records what it costs.

Loss is masked to the assistant turn only. Everything needed to reproduce the adapter is written to the
metrics JSON: base revision, row hashes, hyperparameters, seed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

SYSTEM = ("Translate the following English sentence into Luxembourgish. "
          "Output only the translation.")


def load_rows(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("src") and r.get("tgt_ref"):
                rows.append(r)
    return rows


def row_hash(rows: list[dict]) -> str:
    h = hashlib.sha1()
    for r in rows:
        h.update((r["src"] + "\t" + r["tgt_ref"] + "\n").encode("utf-8"))
    return h.hexdigest()[:12]


def encode_pair(tok, src: str, tgt: str) -> tuple[list[int], list[int]]:
    """Return (input_ids, labels) with labels == -100 on everything up to the assistant turn."""
    prompt = tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": src}],
        tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": src},
         {"role": "assistant", "content": tgt}],
        tokenize=False, add_generation_prompt=False)
    ids_p = tok(prompt, add_special_tokens=False)["input_ids"]
    ids_f = tok(full, add_special_tokens=False)["input_ids"]
    if len(ids_f) <= len(ids_p):
        raise ValueError(f"chat template did not append an assistant turn (prompt={len(ids_p)} "
                         f"full={len(ids_f)}); check tokenizer={tok.name_or_path}")
    labels = [-100] * len(ids_p) + ids_f[len(ids_p):]
    # tail sanity: the supervised span must contain the reference, modulo template wrappers
    tail = tok.decode(labels[len(ids_p):], skip_special_tokens=True).strip()
    if tgt.strip()[:24] not in tail:
        raise ValueError(f"supervised span does not contain the reference text: tail={tail[:80]!r} "
                        f"ref={tgt[:80]!r}")
    return ids_f, labels


def batch_encode(tok, rows: list[dict], max_len: int) -> list[tuple[list[int], list[int]]]:
    out = []
    for r in rows:
        ids, labels = encode_pair(tok, r["src"], r["tgt_ref"])
        if len(ids) > max_len:
            continue
        out.append((ids, labels))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="base model path or hub id")
    ap.add_argument("--train", default="data/processed/gated_condv3/train.jsonl")
    ap.add_argument("--valid", default="data/processed/gated_condv3/valid.jsonl")
    ap.add_argument("--out", required=True, help="adapter directory")
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=0, help="stop early (smoke run)")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--max-len", type=int, default=192)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--no-grad-checkpoint", dest="grad_checkpoint", action="store_false")
    ap.set_defaults(grad_checkpoint=True)
    args = ap.parse_args()

    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    train_rows, valid_rows = load_rows(Path(args.train)), load_rows(Path(args.valid))
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    train_enc = batch_encode(tok, train_rows, args.max_len)
    valid_enc = batch_encode(tok, valid_rows, args.max_len)
    print(f"encoded train={len(train_enc)}/{len(train_rows)} valid={len(valid_enc)}/{len(valid_rows)} "
          f"(dropped: over max_len {args.max_len})")
    if not train_enc:
        raise SystemExit("no trainable rows after length filtering")

    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                                device_map=args.device)
    cfg = LoraConfig(task_type=TaskType.CAUSAL_LM, r=args.lora_r, lora_alpha=args.lora_alpha,
                     lora_dropout=0.05, target_modules="all-linear",
                     bias="none")
    model = get_peft_model(base, cfg)
    if args.grad_checkpoint:
        # Required on a shared card: activations dominate here (median sequence 67 tokens, p99 192,
        # 48 layers), and without checkpointing a 12B bf16 model + one micro-batch OOMed at 31 GiB.
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    n_train = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad)
    print(f"LoRA r={args.lora_r} alpha={args.lora_alpha}: {len(trainable)} tensors, {n_train/1e6:.1f}M params")

    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                            lr=args.lr, weight_decay=args.weight_decay)

    def nll(enc: list[tuple[list[int], list[int]]]) -> float:
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for ids, labels in enc:
                dev = model.device
                inp = torch.tensor([ids], device=dev)
                lab = torch.tensor([labels], device=dev)
                loss = model(input_ids=inp, attention_mask=torch.ones_like(lab),
                             labels=lab, use_cache=False).loss
                tot += float(loss)
                n += 1
        model.train()
        return tot / max(1, n)

    steps_per_epoch = math.ceil(len(train_enc) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    warmup = max(1, int(0.03 * total_steps))

    def lr_at(step: int) -> float:
        if step < warmup:
            return args.lr * step / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return args.lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    model.train()
    opt.zero_grad()
    step = 0
    losses: list[float] = []
    history: list[dict] = []
    order = list(range(len(train_enc)))
    for epoch in range(args.epochs):
        random.shuffle(order)
        for i in range(0, len(order), args.batch_size):
            grp = [train_enc[j] for j in order[i:i + args.batch_size]]
            L = max(len(x[0]) for x in grp)
            pad = tok.pad_token_id
            inputs, labs, attn = [], [], []
            for ids, labels in grp:
                k = L - len(ids)
                inputs.append(ids + [pad] * k)
                labs.append(labels + [-100] * k)
                attn.append([1] * len(ids) + [0] * k)
            dev = model.device
            out = model(input_ids=torch.tensor(inputs, device=dev),
                        attention_mask=torch.tensor(attn, device=dev),
                        labels=torch.tensor(labs, device=dev), use_cache=False)
            (out.loss / args.grad_accum).backward()
            losses.append(float(out.loss))
            if (i // args.batch_size + 1) % args.grad_accum == 0:
                for pg in opt.param_groups:
                    pg["lr"] = lr_at(step)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                opt.zero_grad()
                step += 1
                if step % 25 == 0:
                    rec = {"step": step, "lr": lr_at(step - 1),
                           "loss_mean_last25": round(sum(losses[-25:]) / 25, 4)}
                    history.append(rec)
                    print(f"  step {step}/{total_steps} lr={lr_at(step-1):.2e} "
                          f"loss={rec['loss_mean_last25']}")
                if args.max_steps and step >= args.max_steps:
                    break
        if args.max_steps and step >= args.max_steps:
            break

    valid_nll = nll(valid_enc)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)

    # A short generation sample: a warmup that lowers NLL but still emits English is not a warmup.
    model.eval()
    samples = []
    with torch.no_grad():
        for r in valid_rows[:8]:
            prompt = tok.apply_chat_template(
                [{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["src"]}],
                tokenize=False, add_generation_prompt=True)
            inp = tok(prompt, add_special_tokens=False, return_tensors="pt").to(model.device)
            gen = model.generate(**inp, max_new_tokens=96, do_sample=False,
                                 pad_token_id=tok.pad_token_id, use_cache=False)
            text = tok.decode(gen[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            samples.append({"src": r["src"], "ref": r["tgt_ref"], "gen": text.replace("\n", " ")})

    metrics = {
        "base_model": args.model,
        "dataset": {"train": str(args.train), "valid": str(args.valid),
                    "train_rows": len(train_rows), "valid_rows": len(valid_rows),
                    "train_rows_encoded": len(train_enc), "valid_rows_encoded": len(valid_enc),
                    "train_hash": row_hash(train_rows), "valid_hash": row_hash(valid_rows)},
        "lora": {"r": args.lora_r, "alpha": args.lora_alpha, "dropout": 0.05,
                 "target_modules": "all-linear", "trainable_params": n_train},
        "train": {"epochs": args.epochs, "steps": step, "batch_size": args.batch_size,
                  "grad_accum": args.grad_accum, "lr": args.lr, "weight_decay": args.weight_decay,
                  "max_len": args.max_len, "seed": args.seed,
                  "grad_checkpointing": args.grad_checkpoint,
                  "loss_first25": round(sum(losses[:25]) / max(1, min(25, len(losses))), 4),
                  "loss_last25": round(sum(losses[-25:]) / max(1, min(25, len(losses))), 4)},
        "valid_nll": valid_nll,
        "history": history,
        "sample_generations": samples,
        "next_step": ("re-run scripts/p1_reward_smoke.py with --policy-local-model <base> "
                      "--policy-adapter <out> and compare nonzero_spread_rate / verifier_coverage "
                      "against the base-policy numbers (6.2% unbiased coverage, 31.2% of rollouts judged)"),
    }
    Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
    json.dump(metrics, open(args.metrics, "w"), indent=1, ensure_ascii=False)
    print(f"valid NLL={valid_nll:.4f} steps={step} adapter={out_dir}")
    for s in samples[:3]:
        print(f"  ref: {s['ref'][:80]}\n  gen: {s['gen'][:80]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
