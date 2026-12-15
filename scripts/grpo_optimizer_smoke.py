#!/usr/bin/env python3
"""One single-GPU GRPO-style LoRA update on sampled en->lb translations.

This is an executable optimizer smoke, not the verl/4-GPU training stack or a
quality evaluation. Completion-averaged clipped objective, one optimizer step.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import inspect
import json
from pathlib import Path
import random
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from grammetarl.cards import load_cards_for_reward
from grammetarl.rewards.grammar_reward import grammar_reward_weighted
from grammetarl.validator import TranslationVerifier


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def char_f2(hypothesis: str, reference: str) -> float:
    """Macro-average of character n-gram F2 over n=1..6 (not SacreBLEU chrF)."""
    def clean(s):
        return "".join(unicodedata.normalize("NFKC", s).casefold().split())

    hyp, ref = clean(hypothesis), clean(reference)
    if not hyp or not ref:
        return 0.0
    scores = []
    for n in range(1, min(6, len(ref)) + 1):
        h = Counter(hyp[i:i + n] for i in range(len(hyp) - n + 1))
        r = Counter(ref[i:i + n] for i in range(len(ref) - n + 1))
        common = sum((h & r).values())
        scores.append(5 * common / (4 * sum(r.values()) + sum(h.values())))
    return sum(scores) / len(scores)


def first_stop(ids, eos_ids):
    """Include the first sampled EOS action, but exclude all later padding."""
    return next((i + 1 for i, t in enumerate(ids) if t in eos_ids), len(ids))


def rewards_for_row(row, text, cards, weights, verifier, grammar_weight):
    mt = char_f2(text, row["tgt_ref"])
    report = verifier.verify(row["src"], text, cards) if text.strip() else None
    verdicts = dict(zip(report.rule_ids(), report.verdicts())) if report else {}
    g = grammar_reward_weighted(list(verdicts.values()), [weights[k] for k in verdicts])
    return {"mt": mt, "grammar": g, "reward": (1 - grammar_weight) * mt + grammar_weight * g,
            "verdicts": verdicts, "decided": report.decided if report else 0}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True, help="pre-staged local HF snapshot")
    p.add_argument("--train", type=Path, default=ROOT / "data/processed/gated_condv4_rel_minagg063/train.jsonl")
    p.add_argument("--out", type=Path, required=True, help="new output directory")
    p.add_argument("--groups", type=int, default=4)
    p.add_argument("--rollouts", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=48)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--grammar-weight", type=float, default=0.15)
    args = p.parse_args()
    if (args.groups < 1 or args.rollouts < 2 or args.max_new_tokens < 2
            or not 0 <= args.grammar_weight < 0.5 or not args.model.is_dir()):
        p.error("requires a local model, groups>=1, rollouts>=2, max-new-tokens>=2, 0<=grammar-weight<0.5")
    if not args.train.is_file():
        p.error(f"train JSONL is missing: {args.train}")

    import torch
    from peft import LoraConfig, TaskType, get_peft_model, get_peft_model_state_dict
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        p.error("expose exactly one GPU with CUDA_VISIBLE_DEVICES")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    cards_path = ROOT / "data/rules/mbg_cards_condv4.jsonl"
    reliability_path = ROOT / "data/rules/reliability_condv4_v3.json"
    allow_path = ROOT / "artifacts/audit/gated_condv4_folded_minagg065.json"
    evidence = ROOT / "artifacts/audit/reward_bad_actors.json"
    staleness = ROOT / "artifacts/audit/reliability_staleness_reliability_condv4_v3.json"
    validator_path = ROOT / "grammetarl/validator.py"
    audit = json.loads(staleness.read_text())
    if audit["validator_sha256"] != digest(validator_path)[:16] or audit["stale"]:
        raise SystemExit("reliability audit is stale for this verifier")
    allow = set(json.loads(allow_path.read_text())["allowed_card_ids"])
    weights = {k: v["weight"] for k, v in json.loads(reliability_path.read_text())["rules"].items()
               if k in allow and v["weight"] > 0}
    active, _ = load_cards_for_reward(cards_path, evidence, strict=True)
    cards = {c.id: c for c in active if c.id in weights}
    if set(cards) != allow:
        raise SystemExit("certified rules not present in the strict measured reward set")
    ver = TranslationVerifier(require_applicability=True)
    choices = []
    for line in args.train.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        governed = [cards[c] for c in dict.fromkeys(row.get("gold_rules", [])) if c in cards]
        if (governed and row.get("source") == "techgov_lu_en" and row.get("license") == "CC0-1.0"
                and 5 <= len(row["src"].split()) <= 24 and len(row["tgt_ref"].split()) <= 26):
            choices.append((row, governed))
    if len(choices) < args.groups:
        p.error("insufficient eligible licensed training prompts")
    selected = random.Random(args.seed).sample(choices, args.groups)
    args.out.mkdir(parents=True, exist_ok=False)

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True,
                                                torch_dtype=torch.bfloat16, device_map={"": 0})
    if "logits_to_keep" not in inspect.signature(base.forward).parameters:
        raise SystemExit("smoke model must support logits_to_keep (tested on Gemma 2)")
    # eval() disables dropout, not autograd. This keeps scoring/rollout policy aligned.
    model = get_peft_model(base, LoraConfig(task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16,
                                          lora_dropout=0, target_modules=["q_proj", "v_proj"], bias="none"))
    model.eval()
    trainable = [v for v in model.parameters() if v.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=1e-4, weight_decay=0)
    initial = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
    eos = base.generation_config.eos_token_id or tok.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    if not eos_ids or None in eos_ids or tok.pad_token_id is None:
        raise SystemExit("invalid completion stop/padding tokens")
    cfg = GenerationConfig(do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                           max_new_tokens=args.max_new_tokens, pad_token_id=tok.pad_token_id,
                           eos_token_id=eos, use_cache=False, return_dict_in_generate=True, output_scores=True)
    device = torch.device("cuda:0")
    samples, group_info = [], []

    def advantages(values):
        x = torch.tensor(values, dtype=torch.float32)
        return ((x - x.mean()) / (x.std(unbiased=False) + 1e-6)).tolist()

    for row, row_cards in selected:
        msg = "Translate the English text into Luxembourgish. Output only the translation.\n\n" + row["src"]
        prompt = tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=True,
                                        add_generation_prompt=True, return_tensors="pt").to(device)
        n_prompt = prompt.shape[-1]
        with torch.no_grad():
            gen = model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                                 generation_config=cfg, num_return_sequences=args.rollouts,
                                 use_model_defaults=False)
            sampled = gen.sequences[:, n_prompt:]
            old = torch.stack([x.float().log_softmax(-1).gather(1, sampled[:, i:i+1]).squeeze(1)
                               for i, x in enumerate(gen.scores)], dim=1).cpu()
            ids_cpu = gen.sequences.cpu()
        rows = []
        for i, tail in enumerate(sampled.cpu().tolist()):
            n = first_stop(tail, eos_ids)
            if n < 1:
                raise RuntimeError("no sampled completion token")
            text = tok.decode(tail[:n], skip_special_tokens=True).strip()
            rewards = rewards_for_row(row, text, row_cards, weights, ver, args.grammar_weight)
            rows.append({"type": "rollout", "id": row["id"], "slot": i, "translation": text,
                         "src": row["src"], "reference": row["tgt_ref"], "completion_tokens": n,
                         "hit_length_cap": tail[n - 1] not in eos_ids, **rewards})
        adv = advantages([r["reward"] for r in rows])
        mt_only_adv = advantages([r["mt"] for r in rows])
        group_info.append({"type": "group", "id": row["id"],
                           "grammar_spread": len({r["grammar"] for r in rows}) > 1,
                           "total_spread": len({r["reward"] for r in rows}) > 1,
                           "grammar_changed_advantage": max(abs(a - b) for a, b in zip(adv, mt_only_adv)) > 1e-5})
        for i, (record, a, mt_a) in enumerate(zip(rows, adv, mt_only_adv)):
            record.update(advantage=a, mt_only_advantage=mt_a)
            n = record["completion_tokens"]
            samples.append((ids_cpu[i:i+1, :n_prompt+n], old[i, :n], record))
        del gen, sampled
        print("rollout group", row["id"], "scores", [round(r["reward"], 4) for r in rows], flush=True)
    if not any(r["total_spread"] for r in group_info):
        raise RuntimeError("all group rewards tied: no optimizer smoke possible")

    def logp(x, n):
        logits = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False,
                       logits_to_keep=n + 1).logits[0, :-1, :].float()
        return logits.log_softmax(-1).gather(1, x[0, -n:].unsqueeze(1)).squeeze(1)

    optimizer.zero_grad(set_to_none=True)
    eps, beta = 0.2, 0.02
    mean_loss = 0.0
    initial_kl = 0.0
    max_logratio = 0.0
    for ids, old_cpu, rec in samples:
        x = ids.to(device)
        old = old_cpu.to(device)
        n = len(old)
        with torch.no_grad(), model.disable_adapter():
            ref = logp(x, n)
        current = logp(x, n)
        logratio = current - old
        if not torch.isfinite(logratio).all():
            raise RuntimeError("non-finite current/behavior log-probabilities")
        max_logratio = max(max_logratio, float(logratio.detach().abs().max()))
        if max_logratio > 1.0:
            raise RuntimeError(f"rollout/scoring policy drift before update: max |log ratio| {max_logratio:.3f}")
        ratio = logratio.exp()
        adv = rec["advantage"]
        d = ref - current
        kl = d.exp() - d - 1
        loss = (-torch.minimum(ratio * adv, ratio.clamp(1 - eps, 1 + eps) * adv) + beta * kl).mean()
        (loss / len(samples)).backward()
        mean_loss += float(loss.detach()) / len(samples)
        initial_kl += float(kl.detach().mean()) / len(samples)
    grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True))
    if grad_norm <= 0:
        raise RuntimeError("no gradient before optimizer step")
    optimizer.step()
    updated = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
    if any(not v.isfinite().all() for v in updated.values()):
        raise RuntimeError("non-finite adapter after update")
    delta = max(float((updated[k] - initial[k]).abs().max()) for k in initial)
    if delta <= 0:
        raise RuntimeError("optimizer step did not change adapter parameters")
    checkpoint = args.out / "checkpoint-1"
    model.save_pretrained(checkpoint)
    tok.save_pretrained(checkpoint)
    torch.save(optimizer.state_dict(), checkpoint / "optimizer.pt")
    # PEFT 0.15.2 initializes added adapters in the BF16 base dtype before
    # loading and only upcasts afterward. Prepare a FP32 slot instead, so
    # the FP32 training state round-trips exactly (not just to BF16 precision).
    reload_config = deepcopy(model.peft_config["default"])
    reload_config.inference_mode = True
    model.add_adapter("reload_check", reload_config)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if ".reload_check." in name:
                param.data = param.data.float()
    load_result = model.load_adapter(checkpoint, adapter_name="reload_check", is_trainable=False,
                                     local_files_only=True)
    if load_result.missing_keys or load_result.unexpected_keys:
        raise RuntimeError(f"adapter reload has missing/unexpected keys: {load_result}")
    restored = {k: v.detach().cpu() for k, v in get_peft_model_state_dict(model, adapter_name="reload_check").items()}
    saved_opt = torch.load(checkpoint / "optimizer.pt", map_location="cpu", weights_only=True)
    if (restored.keys() != updated.keys() or not all(torch.equal(v, restored[k]) for k, v in updated.items())
            or {int(v["step"]) for v in saved_opt["state"].values()} != {1}):
        raise RuntimeError("checkpoint reload did not preserve adapter weights and step counter")

    summary = {"type": "summary", "status": "completed", "optimizer_steps": 1,
               "adapter_reload_equal": True, "optimizer_state_step": 1, "checkpoint": str(checkpoint),
               "max_parameter_delta": delta, "gradient_norm_before_clip": grad_norm, "mean_loss": mean_loss,
               "initial_reference_kl": initial_kl, "initial_max_abs_behavior_logratio": max_logratio,
               "groups": args.groups, "rollouts_per_group": args.rollouts,
               "groups_total_spread": sum(r["total_spread"] for r in group_info),
               "groups_grammar_spread": sum(r["grammar_spread"] for r in group_info),
               "groups_grammar_changed_advantage": sum(r["grammar_changed_advantage"] for r in group_info),
               "rollouts_with_grammar_decision": sum(r["decided"] > 0 for _, _, r in samples),
               "mt_weight": 1 - args.grammar_weight, "grammar_weight": args.grammar_weight,
               "objective": "one on-policy completion-averaged clipped GRPO-style AdamW step; base reference KL",
               "metric": "macro character n-gram F2 (1–6), not SacreBLEU chrF",
               "scope": "engineering smoke on selected training prompts; not quality or grammar reward efficacy",
               "base_model": str(args.model.resolve()), "device": torch.cuda.get_device_name(0),
               "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(), "seed": args.seed,
               "sha256": {str(x): digest(x) for x in (args.train, reliability_path, validator_path,
                                                     cards_path, allow_path, evidence, Path(__file__))}}
    tmp = args.out / "grpo_smoke.jsonl.tmp"
    with tmp.open("w", encoding="utf-8") as fp:
        for rec in [summary, *group_info, *(r for _, _, r in samples)]:
            fp.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.rename(args.out / "grpo_smoke.jsonl")
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
