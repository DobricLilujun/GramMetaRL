# GramMetaRL

Compile a descriptive grammar book into **executable grammar constraints**, measure how good each
constraint actually is against professional human translations, and use only the certified ones as a
reinforcement-learning reward for an `en → lb` (English → Luxembourgish) translation agent.

The project's contribution is not "we wrote rules". It is **a measurement contract for rules**: every
constraint that reaches the reward function arrives with a measured agreement rate, a measured
discrimination rate, a measured support count, and a reliability weight derived from them. Numbers that
cannot be measured are reported as undecidable and abstain instead of producing a verdict.

---

## 0. Status at a glance (measured, 2026-12-04)

| item | value | where it comes from |
|---|---|---|
| Gate table | **PASS=39 FAIL=3 WARN=16** | `scripts/smoke_test.py` |
| Unit tests | **66 passed** | `tests/` |
| Cards: 87 book-extracted + 6 corpus-mined (+2 structural POS-lite) | **95** in `mbg_cards_condv4.jsonl` (93 in `mbg_cards_condv3.jsonl`) | `data/rules/mbg_cards_condv4.jsonl` |
| **Reward** card set (what the reward path loads) | **81** = 95 − 14 **measured** removals: 9 bad actors + 4 **inert obligations** + 1 **toothless guard** | `data/rules/mbg_cards_condv4_reward.jsonl`, `artifacts/audit/reward_bad_actors.json`, gate **G43** |
| Rules certified usable (3 axes + support floors, CC0 pool) | **8** (2 book + 6 mined) | `artifacts/audit/rule_quality_condv3_heldout.json` |
| Rules certified on the CC BY-NC pool (reported separately) | **2** (a *different* pair — see §5) | `artifacts/audit/rule_quality_condonly_luxalign.json` |
| Labeled pairs (certified rules only, 100% CC0) | **2,555** | `data/processed/labeled_condv3.jsonl` |
| SFT/RL dataset (train / valid / rule-level held-out) | **2,183 / 243 / 129** (1 of 8 rules held out) | `data/processed/gated_condv3/` |
| Honest false-penalty rate (professional translations penalized) | **22.3%** unweighted / **23.5%** weighted — and **both admission bars now give the identical result** (8 rules / 2,555 labels / 3,907 checks). The old 0.65-vs-0.63 split was a stale reliability weight, not a protocol choice (§7.1, evidence §34) | `artifacts/audit/gated_condv4_freshreliability_minagg065.json`, `_minagg063.json` |
| GRPO advantage coverage, stratified prompt set | **11.9%** of groups [CI 5.2–25.0] | `artifacts/p1/reward_smoke_gemma3_12b_strat.json` |
| GRPO advantage coverage, **card-independent** prompt set (80 prompts × 3 rollouts) | **6.2%** [CI 2.7–13.8] | `artifacts/p1/reward_smoke_gemma3_12b_breadth3.json` |
| Rollouts on which at least one certified rule reaches a verdict (same unbiased set) | **31.2%**; **68.8%** of prompts have no rule firing at all | `artifacts/p1/signal_condv3_breadth3.json` |
| Rules that actually separate policy from professionals (violation gap > 0.05) | **3 of 8** stratified (`cond_if` +44pp); on the unbiased set `possessive` +9.3pp, `negation_not` **−40pp** | `artifacts/p1/signal_condv3_stratified.json`, `artifacts/p1/signal_condv3_breadth3.json` |
| Reward noise floor (reference translation penalized) | **14.3%** stratified / **11.3%** unbiased | the two smoke artifacts above |
| Gradient alignment: reward ranks a rollout pair the way the reference does | stratified **20.0%** (2 vs 8, p=0.11) / unbiased **66.7%** (6 vs 3, p=0.51) — **direction not established** | `artifacts/p1/signal_condv3_{stratified,breadth3}.json` |
| New rules certified by mining the policy's own errors (3 families tried) | **0** | `artifacts/p1/policy_gap_mining.json`, `artifacts/audit/screen_policygap_{fit,heldout}.json` |
| Candidates clearing **all** axes (agreement both halves + >=10 decisive pairs + conc >=0.5 + beats its own placebo band) | **1 of 46** on the 161-group cue6 corpus: `LB_MIN04_negation_not` — the rule with the *most negative* gap (-10pp / -40pp). On the powered shortlist corpus: 1 (`pg_with_vill`, Fisher p=0.048, borderline) | `artifacts/p1/concordance_screen_cue6.json`, `..._shortlist.json` |
| Concordance signals that survived 2-10x more decisive pairs | **0 of 4** — `pg_during_während`, `pg_government_gouf`, `cond_if`, `than` all moved to or across their placebo band | evidence 16.4 |
| Verdict-diversity rate (`divR`) of the exclusion candidates at 161 groups | **0.00** -> zero decisive pairs, untestable at any sane budget | `artifacts/p1/concordance_screen_cue6.json` |
| Advantage coverage on **cue-targeted** prompts (the curriculum lever) | **18.0%** [12.8–24.7] at 161 prompts × 6 rollouts; shortlist set 17.9% | `artifacts/p1/reward_smoke_gemma3_12b_cue6.json` |
| **All 16 source guards are statically decidable** (`(?!` was the last gap) | **16/16 ok**, `never_applicable=[]`, `unguarded=[]`; 123,000 differential checks vs `re.search`, 0 disagreements | p6 branch `scripts/wordboundary_differential.py` -> `artifacts/audit/wordboundary_differential.json`, evidence §28 |
| **Retraction: the 3 "provably unsatisfiable" cards** | **0** sound certificates remain — 2 were a level/scope split with the verifier, 1 was source code; the removal stands on measured penalty rates (94.5 % / 88.8 %) | p6 `artifacts/lean_condv4/analysis.json`, evidence §29 |
| SFT warmup executed (LoRA r16/α32 on 2,183 gated pairs, gemma-3-12b-it) | loss **4.54 → 1.21**, valid NLL **1.25**, 7/8 generations speak Luxembourgish | `artifacts/sft/sft_condv3_metrics.json` |
| Same 80 prompts, two serving stacks (Ollama GGUF vs HF 4-bit in-process) | applicability **identical** (54/15/9/6/3/3/3 decided), coverage delta **0.000**, but gap sign agreement only **5/7**, max move **0.333** | `artifacts/p1/stack_replication_breadth80.json` |
| Per-rule gaps that replicate across stacks | **positive 0/2, negative 2/2** — the anti-professional verdict replicates, the "I can teach" verdict does not | same artifact, gate **G34** |
| Missed applicability of the certified cue rules (upper bound, rule-union scope) | **0.23 – 0.71** blind: `possessive` 0.23 (435 blind pairs), `than` 0.38 (with a comparative evidence frame), `negation_not` 0.64 (932 blind pairs), `comp_that` 0.71 | `artifacts/audit/cue_recall_condv3.json`, gate **G35** |
| **Identical-verdict rate** of judgeable within-group rollout pairs (the reward's real blindness) | **86.7%** (Ollama base) / **89.3%** (local 4-bit base) / **94.7%** (after SFT warmup) / **92.1%** (stratified prompts) | `artifacts/p1/signal_{condv3_breadth3,localbase_breadth80,localsft_breadth80,condv3_stratified}.json` |
| SFT warmup re-scored on the same 80 prompts and the same 4-bit stack | coverage **5.0% → 2.5%**, policy-minus-reference **+0.076 → +0.089**: imitation removed the deviations the rules could catch | `artifacts/p1/reward_smoke_local{base,sft}_breadth80.json`, evidence §16.8 |
| Structural (POS-lite) rules certified on both halves + verifier re-measurement + movement discrimination | `LB_POS_v1_forbidden`: agreement 0.911/0.903 (probe) and **0.993** through the verifier on **11,981** governed pairs, movement discrimination **0.537 [0.47–0.60]**; `LB_POS_negation_after_finite` **not usable** (0.700 agreement, disc 0.496) | `artifacts/audit/p3_lite_probe.json`, `artifacts/audit/poslite_cards_verification.json`, `artifacts/audit/rule_quality_poslite_merged.json`, gates **G36/G36b** |
| **Do the structural cards catch the error when it exists?** (`scripts/structural_bite_probe.py`, errors injected by MOVEMENT) | `LB_POS_v1_forbidden`: bite rate **0.887** (47/53 injected) with **0.000** false-bite on 80 professional references; `LB_POS_negation_after_finite`: bite 1.000 but false-bite 0.333 → stays out of the reward | `artifacts/audit/structural_bite_probe.json`, gate **G37** |
| **Pairwise route CLOSED by a placebo control** (`scripts/pairwise_placebo_control.py`, 250 pairs, base + SFT stack) | a random word shuffle is rejected HARDER than the grammar error: placebo **+158.5 nats** vs error **+50.2** (delta **−108.3**), while the card fires on 10.4% of shuffles and 100% of injected errors. DPO here would teach fluency, not the rule. DPO smoke beforehand: starting-policy pair accuracy **0.999**, margin **+22.1 nats** on 710 held-out pairs = no headroom; the training run was stopped before burning GPU hours | `artifacts/audit/pairwise_placebo_control.json`, `artifacts/dpo/smoke_metrics.json`, gate **G40** |
| **Pairwise negative asset built** (`scripts/make_structure_negatives.py`, operator `grammetarl/rewrites.py`) | `LB_POS_v1_forbidden` **4,808 pairs** at 95.6% admission (chosen = professional the rule does not flag; rejected = same sentence with V1 fronting injected by MOVEMENT; CC0 only); `negation_after_finite` 188 pairs. The first version admitted 0 pairs because it demanded `chosen=satisfied`, which an exclusion card can never return | `artifacts/audit/grammar_pairs.json`, gate **G39 PASS** |
| **Exposure of the withheld cards, on the full pool** (`scripts/withheld_card_exposure.py`) | the 14 withheld cards alone penalise **65.4%** of professional references; the unfiltered 95-card set **76.5%**; the filtered 81-card reward set still **57.4%** unweighted (weighted, per decided check: 23.5% false-penalty) | `artifacts/audit/withheld_card_exposure.json` |
| **Relevance: does the pattern ever match real text?** | of 89 measurable constraints: **84 live, 4 inert obligations, 1 toothless guard, 0 dead source guards**; 33 kinds not measurable are reported as rows | `artifacts/audit/relevance_audit_condv4.json`, gate **G43b** |
| **Card examples are book material and cannot gate a card** (`scripts/card_example_consistency.py`) | my "19/34 cards fail their own examples" claim was my axis, three ways over: ALL-OF vs ANY-OF, discarding examples that merely carry notation (`mäi(n)`, `hiertF`, `a / b / c`), and demanding a card cover its own **contrast set**. After fixing all three: 42 consistent, 4 flagged `examples_unreliable` (flag, never retirement), **1 retired by measurement** — `den|en` fires on **91%** of unrelated professional sentences while its rule is loanword gender. Reward set 81→80 | `artifacts/audit/card_example_consistency.json`, `data/rules/mbg_cards_condv4_reward_repaired.jsonl` |
| **Normalization defect: the corpus has no ASCII apostrophes** | `normalize_text` never folded typographic quotes, yet the CC0 pool uses U+2019 exclusively (**4,420 occurrences, 0 ASCII, 37.5% of sentences**), so every literal-apostrophe pattern — all elision (`d’KI`) — silently matched nothing. Folded. Measured effect: corpus-wide decided checks 28,100 → **32,058** (+14.1%); certified set **unchanged at 8**; published headline **bit-identical**. Weights re-derived as `reliability_condv4_v3.json` (0 stale) because the verifier changed | `grammetarl/validator.py`, gate **G45** |
| **Rule-program closure RETRACTED — the oracle was the wall** (`scripts/oracle_axis_calibration.py`) | the k=6/k=16 closure used `max_corpus_fire=0.05`, which rejects the three-axis-certified comparative rule for firing on **11.4%** of professional sentences. Calibrated between two named rules (certified must pass @0.114; measured-vacuous `LB_d121073f582e` must fail @0.812), the plateau 0.15–0.30 agrees and at 0.20 the *same stored programs* give **32.4% [19.1-49.2]** advantage spread on **515 decisive pairs**, vs 11.8% under the bad ceiling. Not established: a trained gradient, or that admitted programs are semantically right | `artifacts/audit/oracle_axis_calibration.json`, gate **G46** |
| **Applicability sensitivity — the 4th axis, for source-conditional rules** (`scripts/applicability_sensitivity.py`) | destroy the SOURCE cue, keep the professional target byte-identical, the rule must abstain: **10 of 10 measurable rules abstain 98–100%**; 3 rules not measurable (cue too rare). This is the only axis that judges them — target-side discrimination saturates at 1.00 by construction | `artifacts/audit/applicability_sensitivity.json`, gate **G47** |
| **Discrimination now carries a cluster bootstrap** | resampled by **sentence**, not by perturbation; e.g. `LB_d121073f582e` 0.053 [0.023-0.084] (tight, clearly vacuous) vs `LB_2ebda66afe75` 1.000 [1.0-1.0] on **20 clusters** — thin support now announces itself | `artifacts/audit/rule_quality_condv4_v2reliability.json` |
| **Movement operator fixed: punctuation belongs to the slot, punctuation-bearing words never move** | V1 bite rate **0.887 → 0.981** (53/54) with false-penalty still 0.000; `not_a_pure_permutation` failures 3,939 → 24 | `artifacts/audit/structural_bite_probe.json`, G37 |
| **Teachability: does the policy commit the error more than the professionals do?** (`scripts/rule_teachability_table.py`, 11 corpora, prompt-level Fisher at PROMPT level) | card-independent prompts: **5 of 9** usable rules show a positive gap and **0 reaches prompt-level significance** (strongest `cond_if` +0.371, 13/29 vs 1/13, p=0.119); 2 rules run the other way beyond noise (`negation_not` -0.170, `without` -0.333, neither significant); `LB_POS_v1_forbidden` is verifier-only (**0/864** policy vs **0/394** references). cue-targeted: `comparative` +0.136 **p=0.045** (the only significant rule), `cond_if` +0.325 p=0.080. Verdict vocabulary is split on purpose: `TEACHABLE` requires the prompt-level test, `policy-favoured` is a per-check CI statement only | `artifacts/audit/rule_teachability_table.json`, gate **G38** |
| POS-lite FINITE recall is now a tuned instrument, selected on held-out rule agreement | closed list 0.670 → **+32 induced verb types** 0.703 targets-with-FINETE, agreement cost ≤0.001; the 101-type loose variant buys 0.790 coverage but costs 3.5pp on the V1 rule (**there is a cliff**) | `artifacts/audit/poslite_lexicon_ab.json`, `data/rules/poslite_verb_lexicon.json` |
| …and the apparent reward payoff of that structural rule was **an artifact, retracted** | coverage 5.0%→21.2% and identical-verdict 89.3%→81.5% came from *certified vs not-looked-at*: the card violated **0** policies and **0** references. Enforcing one-sided evidence (an exclusion's absence proves nothing) restores condv4 ≡ condv3 byte-for-byte | `artifacts/p1/sig_condv{3,4}_local{base,sft}.json`, evidence §18.4, gate **G36b** |

Headline measured results of 2026-11-28 (see §5.2, §8.5, evidence §16.4–16.8): the concordance shortlist did
not survive power (**0 of 4** signals kept sign and strength at 2–10× more decisive pairs); coverage is a
**curriculum** variable (6.2% → 18.0% by choosing prompts the verifier can judge, without touching a rule);
the **SFT warmup is executed and re-scored**, and it *lowered* signal density (5.0% → 2.5% coverage,
identical-verdict rate 89.3% → 94.7%) because imitation removes the deviations cue rules can see; a
**same-prompt cross-stack replication** shows applicability and coverage reproduce exactly while **positive
per-rule gaps do not replicate at all** (0/2) though negative ones do (2/2), which gate **G34** now blocks;
and for the first time the rules' **recall** is measured: certified cue rules are blind on **23–71%** of the
phenomenon instances their own professional references exhibit (gate **G35**). Gate G34 now blocks ranking
rules by a single-instance gap.

Headline measured result of 2026-11-27 (three parts, all negative, and one of them is a correction of my
own number). (1) **Rule coverage is not the RL bottleneck**: 2 → 8 certified rules raised label yield by a
third and lowered the false-penalty rate, but moved advantage coverage by at most +4.2pp on identical
hypotheses (§8.1, evidence §14). (2) **Before saturation there is applicability**: on card-independent
prompts two thirds of prompts get no verdict from any of the 8 rules, and only 31% of rollouts are judged
at all (§8.2). (3) **Alignment is not yet measurable**: the same reward scores 20.0% concordant on the
stratified set and 66.7% on the unbiased set, and neither differs from chance (p = 0.11 and 0.51) — the
certified rules are blind on 89/120 and 155/240 pairs, and gate **G31** records that the direction of the
reward gradient has not been established. The rules remain a label and evaluation asset. See §8.2, §8.3,
evidence §15.

The three FAIL gates: G21 and G24 are about *predicate* applicability (G21: 5/100 trigger conditions are
in executable form; G24: 26/87 cards carry an admitted predicate) and are bypassed in practice by
`source_conditional` constraints, which derive applicability from the **source** sentence instead of a
target-side predicate; G31 is the unestablished-alignment FAIL above. See §5, §8.2, §12.

### 中文快速上手

```bash
# trux 上的轻量环境（不装 verl，不装 torch）
PY=/raid/yewei/.venvs/gm-lite/bin/python
cd /raid/yewei/projects_yewei/GramMetaRL

$PY -m pytest tests/ -q                                   # 66 passed
$PY scripts/smoke_test.py --cards data/rules/mbg_cards_condv4.jsonl \
    --reward-cards data/rules/mbg_cards_condv4_reward.jsonl \
    --policy-endpoint http://127.0.0.1:11434/v1 --policy-model gemma3:latest   # 门控表 PASS=39 FAIL=3 WARN=16
```

训练/SFT 用另一个环境（`/raid/yewei/.venvs/gm-sft`：torch 2.7.1+cu128、transformers 4.53.2、peft、bnb），
命令见 §8.5；显卡与他人共享，12B 必须梯度检查点 + 4-bit 才能装下，所以 artifact 里必须记录 `policy_stack`
（同一 prompt 集在两套服务栈上测过：适用性完全一致，但 **正向 gap 0/2 复现、负向 gap 2/2 复现**，见 G34）。

重新认证一条规则（留出协议，见 §10）不需要调用任何模型：判定缓存 `data/external/judge_cache.jsonl`
会直接复用。真正会烧时间的是 §4 的 LLM 卡片编译和 §8 的 rollout 采样。

---

## 1. The measurement contract (read this before trusting any number)

A constraint is allowed into the reward only if it passes **three independent axes plus support floors**:

1. **Agreement** — of the pairs where the constraint *decides*, how often does it agree with a
   professional human translation? Measured by `scripts/predicate_gated_audit.py`.
2. **Discrimination** — of the *minimal perturbations* applied to a satisfied check, how many flip to
   violated? A constraint that cannot fail contributes a **constant** reward and therefore a constant,
   useless (or worse: Goodhart-able) gradient. Measured by `scripts/verifier_discrimination.py`.
3. **Non-tautology** — does the applicability predicate restate the constraint itself? A rule whose
   trigger and requirement reduce to the same surface literals can only ever agree with itself.

Support floors: `>= 30` decided checks and `>= 20` attempted perturbations, or the rule is reported
`provisional` rather than certified. Without floors a single lucky pair satisfies the gates.

Three semantic rules that the code enforces, not just documents:

- **Undecidable means abstain.** `equivalence` and `optionality` constraints (they need a morphology
  engine) return no verdict and add no reward term. A silent false positive inside a reward is worse
  than a missing term.
- **Exclusions are one-sided evidence.** A `must_exclude` hit can penalize; the *absence* of a forbidden
  shape cannot certify correctness.
- **`violated` is a noisy negative.** Its weight is the measured agreement. It is never ground truth, and
  `satisfied` labels carry precision equal to that same agreement.

---

## 2. Machines, environments, model endpoints

| machine | role | path | notes |
|---|---|---|---|
| **trux** (`trux-tsubame.uni.lux`) | control plane, everything measured | repo `/raid/yewei/projects_yewei/GramMetaRL` | env `/raid/yewei/.venvs/gm-lite` (no torch, no verl); **SFT/training env** `/raid/yewei/.venvs/gm-sft` (torch 2.7.1+cu128, transformers 4.53.2, peft 0.15.2, bitsandbytes 0.45.3) |
| **gpu7** (DGX Spark, `10.6.32.15`) | the only host that can reach Strata | repo `/home/yiqun/gm_scratch/GramMetaRL`, env `.venv-gm` | LLM compile + judge runs happen here |

| endpoint | URL | model | notes |
|---|---|---|---|
| Strata (gpu7 only) | `http://127.0.0.1:8081/v1` | `qwen3.8-flash-next-iq3_s` | **thinking model**: always send `max_tokens`; `content` comes back `null` when reasoning exhausts the budget. Key in `/home/yiqun/.local/state/strata/launch/iq3_s-256k.json`. Runs MoE experts from the disk tier: ~45 s per card, so batch 3–4 and `--timeout 850`. |
| Ollama (trux) | `http://127.0.0.1:11434/v1` | `gemma3:12b` (usable), `qwen2.5-coder:7b` (not usable) | ~70 s per call for `gemma3:12b`; see §8 |

**Network reality (do not re-discover this):** trux cannot reach gpu7 on 22 or 8081. gpu7 **can** reach
trux, so artifacts move one way only:

```bash
# run on gpu7
rsync -e "ssh -i ~/.ssh/id_ed25519_gm_transfer" -av <dir> \
  yewei@trux-tsubame.uni.lux:/raid/yewei/projects_yewei/GramMetaRL/artifacts/from_gpu7/
```

Code moves between machines via the git remote (`DobricLilujun/GramMetaRL`), never rsync.

**Training / local-policy serving on trux.** The cards are **shared with other users**; at the time of
writing one card had 3–9 GiB free, so a 12B bf16 model does not fit. Consequences that are now in code:
`scripts/sft_warmup.py` uses gradient checkpointing (without it a 12B + one micro-batch OOMed at 31 GiB),
and `grammetarl/local_policy.py` supports 4-bit loading, with the stack stamped into every artifact via
`--policy-quantize`. Base weights live in the HF cache
(`/raid/yewei/.cache/huggingface/hub/models--google--gemma-3-12b-it`, **23 GiB, not tracked**); adapters
live under `artifacts/sft/<name>/` (**not tracked**, ~150 MB each, reproducible from the metrics JSON).

`import grammetarl` must not require a PDF library: `load_cards` lives in `grammetarl/cards.py` and the PDF
entrypoint is resolved lazily, because the SFT/RL environments otherwise could not import the verifier.

---

## 3. Data inventory and the license policy

`data/external/pairs_en_lb.jsonl` — **48,436** sentence pairs, one license tag per row
(`MANIFEST.json` beside it, ingested by `grammetarl/data_sources/external_pairs.py`):

| pool tag | n | license | usage rule |
|---|---|---|---|
| `techgov_lu_en` (Tech-in-GOV "Meisproochegen Iwwersetzungskorpus", LU-EN) | **8,972** | **CC0 1.0** | publishable, and it is the default `--source-filter` of every measurement |
| `luxalign_v3_lb_en` (LuxAlign v3, used reversed `en→lb`) | 39,464 | CC BY-NC 4.0 | usable, but **always reported as a separate pool**; its own card warns pairs are only semantically similar |

Community `Tatoeba`-style pairs (42.8k rows, targets like `"Luxembourgish"`) are **deliberately not
ingested** — probe-only garbage. Per-row provenance lives in `data/external/MANIFEST.json`.

The grammar book itself yields only **14 sentence-grade pairs** out of 164 examples, which is why
rule labels come from compiled verifiers rather than from the book.

Rule: **never merge CC0 and CC BY-NC numbers into one table.** Support expansion on the second pool is
reported in its own artifact (`condonly_luxalign.json`), and the paper quotes both.

---

## 4. Card pipeline (grammar book → executable constraints)

All commands run from the repo root. `grammetarl/training/*` need `PYTHONPATH=.` unless the package is
installed. `main.py` is subcommand-based (`build-mbg`, `retrieve`, `verify`, `init-workspace`,
`migrate-workspace`); the global flags `--workspace-root` / `--namespace` go **before** the subcommand. The
grammar PDF lives at `assets/lb/luxembourgish_grammar.pdf` (not tracked).

```bash
PY=/raid/yewei/.venvs/gm-lite/bin/python

# 1. OCR the book, page-level JSON
$PY scripts/extract_pdf_page_ocr.py --pdf assets/lb/luxembourgish_grammar.pdf \
    --start-page 1 --end-page 40 --dpi 200

# 2. Extract MBG cards (run on gpu7, the only host that can reach Strata)
$PY main.py build-mbg --language lb --source-id LLB_GRAMMAR_2020 \
    --pdf assets/lb/luxembourgish_grammar.pdf \
    --ocr-pages-dir artifacts/ocr/<run> \
    --llm-endpoint http://127.0.0.1:8081/v1 --llm-model qwen3.8-flash-next-iq3_s \
    --llm-timeout 850 --llm-max-tokens 4096
# -> data/rules/mbg_cards.jsonl  (87 cards)
# TRAP: build-mbg defaults --llm-endpoint to http://10.6.32.16:8000/v1 and --llm-model to
# nvidia/Qwen3.6-35B-A3B-NVFP4, i.e. a server on another machine. Always override both.

# 2b. single-sentence inspection, no model needed
$PY main.py retrieve --cards data/rules/mbg_cards_condonly.jsonl \
    --sentence "Our children are taller than their parents." --top-k 3
$PY main.py verify --cards data/rules/mbg_cards_condonly.jsonl \
    --sentence "Our children are taller than their parents." \
    --translation "Eis Kanner si méi grouss wéi hir Elteren." \
    --rule-ids LB_9789dfb15623,LB_946a24dd25d6
# -> both certified rules decide 'satisfied', with the source-derived applicability trace in `messages`

# 3. Compile applicability predicates, then repair/recompile constraints.
#    Admission is strict and local: a card is rejected if its own example violates it.
$PY scripts/compile_triggers.py     --cards data/rules/mbg_cards.jsonl --out data/rules/mbg_cards_app.jsonl \
    --endpoint http://127.0.0.1:8081/v1 --model qwen3.8-flash-next-iq3_s --batch-size 4 --timeout 850
$PY scripts/repair_constraints.py   --cards data/rules/mbg_cards_app.jsonl --audit <audit.json> --out data/rules/mbg_cards_repaired.jsonl
$PY scripts/recompile_constraints.py --cards data/rules/mbg_cards_repaired.jsonl --audit <audit.json> \
    --out data/rules/mbg_cards_recompiled.jsonl --endpoint ... --model ... --batch-size 4 --timeout 850
$PY scripts/triage_constraints.py   --cards data/rules/mbg_cards_recompiled.jsonl --audit <audit.json> \
    --min-support 10 --max-violation 0.3 --out data/rules/mbg_cards_triaged.jsonl
```

Measured acceptance, in order (these are the honest yield numbers, not a bug report):

| step | result |
|---|---|
| trigger compilation | 21/87 predicates accepted on first admission; 12 `llm_check` give-ups after the prompt was strengthened (was 46) |
| constraint recompilation | 48/87 constraint *kinds* changed (27 → `must_include_any_regex`, 8 → `optionality`, 3 → `equivalence`, 19 → `llm_check`) |
| predicate precision, bulk LLM-compiled | **0.041** micro — useless |
| predicate precision, hand-authored | **0.347** — 8.5× better, still weak |
| `source_conditional` condition precision | **0.50–0.57** — the only applicability route that works |

Tracked card sets (`data/rules/`, all 87 rows unless noted): `mbg_cards{,_app,_repaired,_recompiled,
_recompiled_manual,_triaged}.jsonl`; the precise 50-card subsets `mbg_cards_precise{,_app,_manual}.jsonl`;
`mbg_cards_conditional.jsonl` (conditions added) and **`mbg_cards_condonly.jsonl`** (conditions *replace*
the predicate-bearing constraints — this is the set every current number is measured on; 5 cards carry
`source_conditional` constraints, 6 constraints total, one of them `negate: true`).

Adding a source-conditional constraint is gated, never free:

```bash
$PY scripts/apply_source_conditionals.py --cards data/rules/mbg_cards_recompiled_manual.jsonl \
    --spec data/rules/source_conditionals.json --replace --out data/rules/mbg_cards_condonly.jsonl
```

Admission requires that both regexes compile, the **source** pattern fires on the card's own examples,
and the **target** values hold on those examples (inverted for `negate`). It has rejected 2 of my own
attempts: `\b[a-z]{3,}er\b` matched `after/under/number`, and a perfect-tense pattern missed the
irregular `built`.

---

## 5. The measurement stack

Every script below is zero-LLM by default: it replays the judge cache (`data/external/judge_cache.jsonl`,
8,868 lines, keyed by `(pair, card)`, first-wins). So re-measuring after any card change is free.

| script | what it answers | key flags |
|---|---|---|
| `scripts/label_with_judge.py` | "is this rule *applicable* to this pair?" (model-judged, cached) | `--judge-all --card-ids` (retrieval mode deliberately skips predicate-bearing cards, which is why their precision was unmeasurable before) |
| `scripts/audit_constraint_precision.py` | violation rate + verified-label count per card set | `--emit-pairs` makes one code path the source of truth for both precision **and** yield |
| `scripts/validate_triggers.py` | predicate/applicability precision & recall against the judge cache | `--split-rows` for fit/held-out |
| `scripts/predicate_gated_audit.py` | constraint agreement under a consistent denominator | `--rows 4000` (fit), `--skip 4000` (measure) |
| `scripts/build_reliability_table.py` | weight = `clamp(2p-1, 0, 1)` on support-shrunk agreement | unmeasured or coin-flip rules get weight **0** and cannot move the reward |
| `scripts/verifier_discrimination.py` | does the check ever flip? (token-level minimal perturbations) | `--perturbations 3` |
| `scripts/rule_quality_matrix.py` | the three axes + `usable` / `provisional` verdicts | `--skip`, `--min-support 30`, `--min-tested 20`, `--reliability <fit table>` |
| `scripts/violation_decomposition.py` | **why** a rule disagrees with professionals | `--bucket 'NAME=REGEX'` (repeatable, first match wins) |
| `scripts/match_context_audit.py` | what token actually *satisfies* a check (false-satisfy audit) | `--rollouts` from a P1 smoke log |
| `scripts/gated_pipeline_measurement.py` | end-to-end: which rules may label pairs, and the honest yield | **`--quality`** = admit only matrix-certified rules |

Current verdicts (CC0 pool, `artifacts/audit/rule_quality_conditional.json`; `n` = decided checks that
agree, `pert` = perturbations attempted):

```
usable        2   LB_9789dfb15623  comparative      agree 0.755 / n=310   / disc 75.3% (pert 300)
                  LB_946a24dd25d6  possessives      agree 0.697 / n=1,973 / disc 91.4% (pert 162)
provisional   2   LB_363a21684c8f  een-prohibition  agree 0.939 / n=29    / disc 100%  (support < 30)
                  LB_55471d5dc4b4  -                agree 0.600 / n=1     / disc 100%  (the reason floors exist)
vacuous       3   LB_d121073f582e  disc  5.3% (n=2,041 - a constant reward), LB_374581869ba8 8.4%,
                  LB_e51077fe7961  disc 17.6%
self-restating 1  LB_27c64c1f7e4b  polite address: predicate == its own constraint (n=1,993, disc 70.2%);
                                     judged applicable in 0/292 pairs because English marks no formality
below floor    1  LB_2ebda66afe75  kinship borrowing: agree 0.595 on CC0 (n=33) - certifies on the other pool
```

The same cards measured on the **CC BY-NC pool** (`artifacts/audit/rule_quality_condonly_luxalign.json`
rebuild it; `rule_quality_condonly_luxalign.json` is the matrix view) certify a *different* pair:
`LB_363a21684c8f` (agree 0.945 / n=361 / disc 100%) and `LB_2ebda66afe75` (0.762 / n=38 / disc 100%), while
the comparative rule **drops to 0.626 and fails there**. Certification is pool-dependent, which is exactly
why the two pools are never merged into one number.

Discrimination is **sample-sensitive**: the `-en` plural rule measured 5.3% on the full pool and 31.5% on
the held-out slice with identical code, and the possessive rule read 92.6% in one sample and 91.4% in
another. Single percentages over-claim; no confidence intervals yet.

### 5.1 Corpus-mined `source_conditional` rules (2026-11-27)

Hand-authored conditionals mostly failed: past perfect 0.30, 2sg clitic 0.23, `eng`+cardinal 0.08 held out
(evidence §14.1). The property that predicts survival is **how obligatory the target form is**, not regex
care. So new rules are mined from the corpus and screened, not invented:

```bash
# candidates (22) live in data/rules/screened_conditionals.json; screen on the FIT half only
$PY scripts/screen_source_conditionals.py --candidates data/rules/screened_conditionals.json \
    --rows 4000 --out artifacts/audit/screen_conditionals_fit.json
$PY scripts/screen_source_conditionals.py --candidates data/rules/screened_conditionals.json \
    --skip 4000 --out artifacts/audit/screen_conditionals_heldout.json
# a candidate ships only if BOTH halves clear agree>=0.65, disc>=0.5, n>=30, tested>=20

# certified candidates -> real MBG cards with honest provenance
$PY scripts/make_mined_cards.py            # -> data/rules/mbg_cards_mined.jsonl (6 cards)
$PY scripts/apply_source_conditionals.py --cards data/rules/mbg_cards_condv2.jsonl \
    --specs data/rules/source_conditionals_v2.json --out data/rules/mbg_cards_condv3.jsonl

# then the normal held-out certification on the merged set
$PY scripts/predicate_gated_audit.py --cards data/rules/mbg_cards_condv3.jsonl --rows 4000 \
    --emit-reliability data/rules/reliability_condv3_fit.json --out artifacts/audit/condv3_fit.json
$PY scripts/rule_quality_matrix.py --cards data/rules/mbg_cards_condv3.jsonl --skip 4000 \
    --reliability data/rules/reliability_condv3_fit.json \
    --out artifacts/audit/rule_quality_condv3_heldout.json
```

Mined cards carry `source.source_id = CORPUS_MINED_TECHGOV`, `rule_status = "variable"` (there is no
`statistical` in the schema), an excerpt that states "no book evidence", and examples drawn from the **fit
half** so the card self-test does not leak the held-out certification. Two protocol traps found while
building this: `verifier_discrimination.corrupt_all` defaults to `min_instances=2` and silently returns
nothing for single-instance cues (screening passes `min_instances=1`, otherwise `tested` collapses and a
rule is called "too thin" because of the probe); and a loose **source** condition is as damaging as a loose
predicate — `-est` fired on `interest`/`request`/`suggest`, and `as … as` matched across unrelated `as`
tokens.

---

### 5.2 Missed applicability — the axis certification cannot see (measured 2026-11-28, evidence §17)

Agreement is measured only where the cue already fired, discrimination is vacuous for cue rules, and
non-tautology says nothing about recall. So `scripts/cue_recall_probe.py` decomposes the pool for every
certified rule into four cells: source cue + reference form / cue only / **reference form without cue** /
neither. The third cell is a phenomenon instance the rule cannot see.

```bash
$PY scripts/cue_recall_probe.py --cards data/rules/mbg_cards_condv3.jsonl \
    --quality artifacts/audit/rule_quality_condv3_heldout.json \
    --evidence-patterns data/rules/cue_recall_evidence.json \
    --out artifacts/audit/cue_recall_condv3.json
```

Measured (upper bounds, rule-union scope for multi-constraint cards):

| rule | cue+form | cue-only | **blind (form-only)** | missed-applicability | cue-side precision proxy |
|---|---|---|---|---|---|
| `LB_946a24dd25d6` possessive (union of 3) | 1,436 | 537 | 435 | **0.23** | 0.73 |
| `LB_MIN06_without` | 65 | 29 | 22 | 0.25 | 0.69 |
| `LB_MIN05_than` (comparative frame) | 74 | 98 | 46 | 0.38 | **0.43** |
| `LB_MIN02_cond_if` | 231 | 50 | 260 | 0.53 | 0.82 |
| `LB_9789dfb15623` comparative (book) | 235 | 75 | 394 | 0.63 | 0.76 |
| `LB_MIN03_every_each` (frame) | 117 | 53 | 197 | 0.63 | 0.69 |
| `LB_MIN04_negation_not` | 534 | 47 | 932 | 0.64 | 0.92 |
| `LB_MIN01_comp_that` | 244 | 82 | 597 | 0.71 | 0.75 |

Three things this says:

1. **Scope changes the verdict**: the possessive card looks **0.80** blind if you read one constraint
   (`their`) and **0.23** blind at the card level, because a sibling constraint covers `our → eis`. A test
   pins the union semantics.
2. **The numbers are upper bounds and the bound is loose where forms are homophonous**: bare matching called
   `wéi wäit gräift d'KI` ('**how** far does AI reach') a missed comparative, inflating `than` from 0.38 to
   0.85. `data/rules/cue_recall_evidence.json` tightens only the *evidence* side, never a rule definition,
   and the probe prints the blind samples for hand audit.
3. **The same probe predicts a false penalty before any RL**: with the comparative frame as evidence, the
   cue-side precision proxy for `than` is 0.43 — when English has 'than', professionals use the analytic
   `méi … wéi` frame only 43% of the time. Penalizing the rest is exactly the 22–30% false-penalty
   mechanism, visible statically.

Gate **G35** carries these numbers. Closing the blind cells needs POS/morphology-keyed applicability with
multiple realizations (P3), not more cue words.

### 5.3 Structural (POS-lite) constraints — the P3-lite probe, and a self-retraction (measured 2026-11-29, evidence §18)

The recall table in §5.2 says the cue rules are blind on 23–71% of their own phenomena, so the surviving
hypothesis was that the teachable signal is *structural*: verb position, negation placement, inflection.
`grammetarl/poslite.py` is a dependency-free POS-lite tagger (lexicon + endings, self-declared `U` for
anything it cannot justify), and `scripts/p3_lite_probe.py` scores six structural hypotheses on both halves
of the 48,436-pair pool with **two perturbation geometries**:

```bash
$PY scripts/p3_lite_probe.py --discriminate 900 --disc-every 4 --swaps-per-case 14 \
  --out artifacts/audit/p3_lite_probe.json
$PY scripts/make_poslite_cards.py --rows 12000            # ships cards + re-measures them
$PY scripts/make_poslite_quality.py                      # admits them into the SAME quality gate
```

| hypothesis | fit / held agreement | adjacent-swap disc | **movement** disc [95% CI] | verdict |
|---|---|---|---|---|
| verb-second within 2 tokens | 0.528 (17,334) / 0.491 (18,141) | 0.024 | 0.190 [0.14–0.25] | fails agreement — **needs constituents, not tokens** |
| subordinate clause verb near end | 0.805 (1,656) / 0.807 (1,898) | 0.007 | 0.172 [0.13–0.22] | fails discrimination |
| negation after the finite verb | 0.672 (1,584) / 0.663 (1,503) | 0.032 | 0.496 [0.45–0.54] | just under both bars |
| **declarative clause does not open with its finite verb** | 0.911 (19,028) / 0.903 (20,089) | 0.031 | **0.537 [0.47–0.60]** | **certified** |
| English superlative realised analytically | 0.247 / 0.244 | – | 0.000 | fails |

Two methodological findings the project now carries:
**perturbation geometry is part of the measurement** (adjacent transposition gives 0.007–0.045 for order
rules because it never moves the verb; movement gives 0.13–0.54), and the **V2 failure is a segmentation
limit, not a refutation** — Luxembourgish V2 counts constituents, so a token-counting span cannot decide it.

The cards (`kind: pos_conditional`, regex over `word/TAG …`) are re-measured **through the production
verifier** before shipping, which found two encoding defects the probe could not see (an over-anchored
pattern drove agreement to 0.008; without a `requires_tags: ["FINITE"]` precondition the card penalised pairs
where the tagger had never seen a finite verb). The validator now **abstains when its instrument cannot see
the construction** and reports the blind rate per rule (36% for the V1 rule).

**Then the payoff number retracted itself.** Admitting the certified structural rule seemed to break the
signal wall — advantage coverage 5.0% → 21.2%, verifier coverage 31.2% → 76.2%, identical-verdict rate
89.3% → 81.5%. It did not: the card's own row reports **policy_violated_rate = 0.000 and
reference_violated_rate = 0.000**, so every unit of that "signal" was the difference between *certified*
(rollout happened to contain an auxiliary the tagger knows) and *not looked at*. Making a positional
prohibition **one-sided evidence** (its absence cannot certify, verdict stays `unknown`) returns condv4 to
byte-identical condv3 numbers. Gates **G36** (structural admission, reported next to the *punitive* rate) and
**G36b** (the one-sidedness probe, executed in every gate run) pin this down. Lesson for the paper:
**certification is not punishability** — the cue rules punish but are saturated, the structural rule is
applicable and discriminating but violates nobody on this corpus.

## 6. Labels and the training dataset

```bash
# labels: only matrix-certified rules, reliability-weighted, applicability required.
# # The card set here is the REWARD set (81): condv4 minus 14 measured removals - 9 bad actors at
# rate >= 0.80, 4 inert obligations and 1 toothless guard whose pattern matches nothing (evidence
# section 31/32). Labels/eval may use full condv4; this is what the reward path sees.
$PY scripts/gated_pipeline_measurement.py \
    --cards data/rules/mbg_cards_condv4_reward.jsonl \
    --reliability data/rules/reliability_condv4_v2.json \
    --quality artifacts/audit/rule_quality_poslite_merged.json --min-agreement 0.65 \
    --rows 0 --source-filter techgov_lu_en \
    --labeled-out data/processed/labeled_condv4_rewardset.jsonl \
    --out artifacts/audit/gated_condv4_rel_minagg065.json
# ALSO RUN THE OTHER BAR (both are first-class; the published dataset sits at 0.63):
#   --min-agreement 0.63 --labeled-out data/processed/labeled_condv4_rel_minagg063.jsonl \
#   --out artifacts/audit/gated_condv4_rel_minagg063.json
# then: grammetarl/training/build_dataset.py --from-cards data/rules/mbg_cards_condv4_reward.jsonl \
#         --external-tagged data/processed/labeled_condv4_rel_minagg063.jsonl \
#         --out-dir gated_condv4_rel_minagg063 --no-lexicon
# -> at --min-agreement 0.65 (reliability v2): 8 rules / 2,555 labels / 3,907 checks / FP 22.294%
#    ...identical at 0.63. With the pre-2026-12-13 table, 0.65 gave 7 rules / 1,336 / 16.5% — that
#    difference was a stale agreement estimate for one rule, not a bar choice (evidence §34).
#    (weighted 18.3%), 7 rewarded rules. THE BAR IS PART OF THE NUMBER: at 0.63 the same command
#    returns the previously published 2,555 / 3,907 / 22.3% (weighted 23.9%) and 8 rules, because
#    LB_946a24dd25d6 sits at agreement 0.636 IN THE OLD TABLE; measured by the current verifier over
#    the full pool it is 0.697 at n=1,973, and the two bars agree. Every gated artifact writes a
#    `protocol` block naming the reliability file it used.
#    + per_rule_penalty_load: the rewarded rules sit between 0.081 and 0.309, i.e. no single rule
#      dominates the grammar term (evidence §27, §30.5).

# dataset: pair-level splits + rule-level held-out
PYTHONPATH=. $PY grammetarl/training/build_dataset.py \
    --from-cards data/rules/mbg_cards_condv3.jsonl \
    --external-tagged data/processed/labeled_condv3.jsonl \
    --out-dir gated_condv3 --no-lexicon
# -> train 2,183 / valid 243 / valid_rules_heldout 129  (1 of 8 rules held out, overlap 0, 100% CC0-1.0)
```

**Rule-level held-out became measurable only after the rule set reached 8.** At 2 certified rules it was
undefined (`valid_rules_heldout.jsonl` was empty, which §13 of the evidence doc reports rather than
hides); now one rule (`LB_MIN03_every_each`) is held out entirely and 129 pairs score cross-rule
generalization. `data/processed/labeled_condonly.jsonl` (1,585 rows, 2 rules) and
`labeled_conditional.jsonl` (3,269 rows, pre-discrimination-gate, ~2,000 checks from a rule that cannot
bite) are both superseded by `labeled_condv3.jsonl`.

Reward-side sanity check (no policy involved):

```bash
$PY scripts/reward_sanity_check.py --cards data/rules/mbg_cards_condonly.jsonl \
    --reliability data/rules/reliability_condonly.json --require-applicability
```

---

## 7. Reward: weighting and the enforced weight band

- `grammetarl/rewards/reliability.py` — `ReliabilityTable.load(...)`, `.weights(rule_ids)`.
- `grammetarl/rewards/grammar_reward.py::grammar_reward_weighted(verdicts, weights)` — weighted mean over
  the checks that *earned* a weight. All weights equal ⇒ identical to the unweighted mean; weight 0 ⇒
  the check disappears.
- `grammetarl/configs/reward/grammar_reward.yaml` — **grammar 0.45 / mt 0.30 / tool 0.10 / trace 0.10 /
  efficiency 0.05**, and gate **G29** enforces the two measured constraints behind it:
  `w_grammar > w_mt` (the contribution must not be outvotable by a reference metric) **and**
  `w_mt + w_tool > 0` (a grammar-only reward is farmable — see §12).

Measured effect of weighting on professional translations: false penalties drop **52.9% → 25.1%**
(recompiled cards) and **33.3% → 6.1%** (triaged cards).

### 7.1 The reward card set is filtered at load time (measured 2026-12-04, evidence §27)

The reward path does **not** load `mbg_cards_condv4.jsonl`; it loads
`data/rules/mbg_cards_condv4_reward.jsonl` (**81** cards). `grammetarl/cards.py::load_cards_for_reward`
removes any card measured as a **bad actor** — it penalises ≥ 80 % of the professional references it
decides, at ≥ 30 decided checks — or as **non-firing**, in four measured classes
(`scripts/reward_bad_actors.py` → `artifacts/audit/reward_bad_actors.json`, 14 removals over the full
8,972-pair CC0 pool):

| class | what was measured | n removed |
|---|---|---|
| measured bad actor | penalises ≥ 80 % of the professionals it decides (≥ 30 checks) | 9 |
| measured penalty-only | as above, and no stored hypothesis commits the error | 0 (absorbed into the row above at full pool) |
| **measured inert obligation** | its inclusion pattern matched **0 / 8,972** professional targets | 4 |
| **measured toothless guard** | its exclusion pattern matched nothing, yet carried reliability weight **0.8857** | 1 |

The filter prints each removal with its rate, and raises if the evidence file is missing **or removes
nothing** (`--keep-measured-bad-actors` is the escape hatch). Gate **G43** audits the set; gate **G43b**
checks the two independent artifacts agree (`artifacts/audit/relevance_audit_condv4.json`).

**Measured effect on the published label path: zero.** Re-running the gated pipeline after the relevance
filtering reproduced the label counts bit-exactly, because a card that never fires never contributed a
decided check. Relevance filtering protects the unweighted default reward and the reliability table; it is
**not** a correction to the published
numbers, and must not be presented as one.

**Both bars are first-class, and now indistinguishable.** With a reliability table re-measured by the
verifier that runs (§7.1a), `0.65` and `0.63` admit the **same eight rules** and produce identical
labels (2,555), checks (3,907) and false-penalty rates (0.22294 unweighted / 0.23486 weighted). The
earlier divergence — 7 rules / 1,336 labels / 16.457 % at 0.65 — was not a protocol choice: it was one
rule's agreement estimate (0.6361 from a subset audit, 0.6965 at n=1,973 measured now) straddling the
bar. Both dataset builds are kept (`gated_condv4_rel_minagg065`, `gated_condv4_rel_minagg063`), and the
0.63 one reproduces the published split exactly: train 2,183 / valid 243 / rule-heldout 129

### 7.1a The reliability table is a measurement, and it goes stale

A weight is `clamp(2p-1,0,1)` on an agreement estimate — and agreement is produced by `_check_constraint`.
When the verifier's decision semantics change, the table does not change with them. Two of ours were
measurements of a verifier that no longer exists:

| card | stale weight | same card, current verifier | why |
|---|---|---|---|
| `LB_20ad587cbb47` | **0.8857** (31 checks, 0 violations) | **decides 0 checks** in 8,972 pairs | its exclusion matches nothing, and an unmatched exclusion used to certify `satisfied`; precision weighting then crowned the one rule that cannot act |
| `LB_POS_v1_forbidden` | **0.9838** (agreement 0.993 / 11,981) | **weight 0** — decides 79, violates **79/79** | that agreement predates the one-sided-evidence fix, which removed a prohibition's satisfied branch |

Whole-table result: **7 of 22 positive weights decide nothing today; 11 of 22 fail a 0.15 tolerance.**
So the table is reproducible-or-fail, not trusted:

```bash
# rebuild the table from a full-pool audit with the RUNNING verifier
$PY scripts/predicate_gated_audit.py --cards data/rules/mbg_cards_condv4.jsonl --rows 0 --sample 0 \
    --source-filter techgov_lu_en --out artifacts/audit/precision_condv4_currentvalidator.json
$PY scripts/build_reliability_table.py --audit artifacts/audit/precision_condv4_currentvalidator.json \
    --extra-measured artifacts/audit/rule_quality_poslite_merged.json \
    --out data/rules/reliability_condv4_v2.json
#   -> support floor: a weight earned on <30 decided checks is zeroed (--min-weight-support)
#   -> relevance gate: a card whose patterns never fire is zeroed (--relevance, gate G43b)
#   -> REFUSES the pre-one-sided-fix agreement artifact; use --from-current-scan instead

# then prove the table is still true of the code that runs (gate G45 reads this artifact)
$PY scripts/reliability_staleness_check.py --reliability data/rules/reliability_condv4_v2.json \
    --out artifacts/audit/reliability_staleness_reliability_condv4_v2.json
```

G45 refuses the artifact if `validator_sha256` no longer matches `grammetarl/validator.py` — otherwise the
gate would certify a claim about a verifier that has since changed. `data/rules/reliability_condv4.json`
(11 stale weights by this test) is kept for provenance only; **commands now name `reliability_condv4_v2.json`**
(evidence §34).

**Correction (2026-12-07, evidence §29).** The phrase "provably unsatisfiable" above no longer holds.
On the p6 branch a guard now replays every "no string can satisfy this card" verdict against real
corpus targets with the production verifier, and it contradicted **2 of the 3** certificates: the
formal layer resolved a constraint's level as `level or "sentence"` while the verifier resolves it as
`level or infer_level(pattern)` (which gives `token` for an anchored whole-form pattern like
`^(dat|d')$`), and `obligation_dfa` then intersected **per-token** languages — a different question
from the card's obligation. The third card's constraint value was `adjective_suffix == '-em'`, i.e.
source code. The number of sound unsatisfiability certificates in the shipped set is now **0**.

The **removal decision still stands**, on measurement: those cards put a negative grammar term on
94.5 % / 88.8 % of professional translations. But it must not be re-derived from the formal filter:
re-running the p6 quarantine now writes **zero** removals, and pointing main at that file would
silently return the cards to the reward path (false-penalty 22.29 % -> 23.69 %, and the 44 %
professional-penalty exposure back). Until the filter reason is re-expressed as *measured bad actor*,
main's `artifacts/audit/formal_quarantine.json` and p6's are **not interchangeable**.

---

## 8. P1 reward smoke: is the reward a usable RL signal?

`scripts/p1_reward_smoke.py` runs the reward half of GRPO on real rollouts. It does **not** train, and
`verl` is deliberately not installed in this environment (it would conflict with the extraction stack).

```bash
# the honest protocol: stratify prompt selection so every certified rule gets its own groups
$PY scripts/p1_reward_smoke.py --prompts-per-rule 6 --rollouts 3 --temperature 0.9 \
    --cards data/rules/mbg_cards_condv3.jsonl \
    --reliability data/rules/reliability_condv3_fit.json \
    --quality artifacts/audit/rule_quality_condv3_heldout.json \
    --policy-endpoint http://127.0.0.1:11434/v1 --policy-model gemma3:12b \
    --timeout 400 --max-tokens 220 \
    --out artifacts/p1/reward_smoke_gemma3_12b_strat.json \
    --rollout-log artifacts/p1/rollouts_gemma3_12b_strat.jsonl   # log is not tracked, JSON is
# rollout 0 of every group is greedy (temperature 0), the rest at --temperature; recorded in the artifact
```

Measured per policy:

| policy | Luxembourgish? | `nonzero_spread_rate` | reading |
|---|---|---|---|
| `gemma3:12b`, 8 rules, **stratified** | real, imperfect | **0.119** [CI 0.052–0.25] | the defensible number: 42 groups, 6 per rule; `reference_penalized_rate` 14.3%; `policy_minus_reference` −0.092 |
| `gemma3:12b`, 2 rules, first-decided prompts | real, imperfect | 0.292 | superseded as a headline: that prompt set was selected by the 2-rule set, so it flattered it |
| `qwen2.5-coder:7b` | gibberish | 0.0 | every rollout scores −1.0 → zero advantage |
| `qwen2.5:14b` | gibberish | 0.0 | same |
| `gemma3:4b-it-fp16` | weak/gibberish | 0.0 | same |
| `qwen3:32b`, `gpt-oss:20b` | — | — | never answered within 400 s on trux |

**Capability is the first-order effect.** A policy with no target-language competence cannot be trained by
this reward at all, because a group of identical rewards has zero advantage. That is the empirical
argument for the SFT warmup step in `paper/research_plans/P1_card_to_verifier_reward.md`.

### 8.1 Coverage is not the bottleneck (measured 2026-11-27, evidence §14)

Going 2 → 8 certified rules raised label yield (+61% labelled pairs) and *lowered* the false-penalty rate
(28.9% → 22.3%), but the RL readout went the other way: 29.2% → 16.7% spread rate. That comparison was
confounded: `--prompts N` selects "the first pairs whose reference decides a rule", so the rule set
changes the prompt set. `scripts/p1_signal_by_rule.py` re-scores the **stored hypotheses** offline (zero
model calls) and reproduced the online 29.2% exactly, then held hypotheses fixed:

| hypothesis set | 2 rules | 8 rules |
|---|---|---|
| prompts selected by the 2-rule set | 29.2% | 29.2% |
| prompts selected by the 8-rule set | 12.5% | 16.7% |

Per-rule readout on the stratified run (18 policy checks per rule) is what actually tells you which rules
belong in a reward — policy violation rate vs the professional reference's:

| rule | policy viol | ref viol | gap | creates group spread |
|---|---|---|---|---|
| `LB_MIN02_cond_if` | 61.1% | 16.7% | **+44.4pp** | 1/42 |
| `LB_MIN03_every_each` | 38.9% | 33.3% | +5.6 | 1/42 |
| `LB_MIN01_comp_that` | 5.6% | 0.0% | +5.6 | 1/42 |
| `LB_MIN05_than` | 16.7% | 16.7% | 0.0 | 0/42 |
| `LB_9789dfb15623` comparative | 0.0% | 0.0% | 0.0 | 0/42 |
| `LB_946a24dd25d6` possessive | 7.4% | 11.1% | −3.7 | 1/42 |
| `LB_MIN06_without` | 27.8% | 33.3% | −5.6 | 1/42 |
| `LB_MIN04_negation_not` | 0.0% | 10.0% | **−10.0** | 0/42 |

Three readings, all of them measurements:

1. A rule can be **saturated**: `negation_not` is the highest-agreement mined rule (0.89 held-out), fires
   on 30 rollouts, and the 12B satisfies it 100% of the time → zero advantage.
2. A certified rule can have a **negative gap**: it penalises professional translations more often than
   the policy, so in RL it pulls the policy away from professional usage. Gate **G30** names these.
3. Rollouts are not degenerate (mean distinct hypotheses per group 2.93 of 3; greedy-vs-sampled text
   similarity 0.812), so the missing signal is in **what the rules look at**, not in sampling.

```bash
# reproduce the table above from a rollout log, offline, no model calls
$PY scripts/p1_signal_by_rule.py --rollout-log artifacts/p1/rollouts_gemma3_12b_strat.jsonl \
    --out artifacts/p1/signal_condv3_stratified.json
# compare rule subsets on identical hypotheses (the paired test that removed the confound):
$PY scripts/p1_signal_by_rule.py --rollout-log artifacts/p1/rollouts_gemma3_12b.jsonl \
    --rule-ids LB_946a24dd25d6,LB_9789dfb15623 --out /tmp/sig.json
```

### 8.2 Reward readiness: applicability, then coverage, then alignment (measured 2026-11-27, evidence §15)

**First correction, against myself.** The first "unbiased prompt set" number in this repo — advantage
coverage 0.0% — came from a corpus run with `--rollouts 1`. A group of one rollout has spread **0 by
construction**, so 0.0% was arithmetic, not a measurement. Both tools now refuse to report it that way:
`p1_reward_smoke.py` writes `"nonzero_spread_rate": null` plus a `spread_undefined` reason when
`--rollouts < 2`, and `p1_signal_by_rule.py` hard-stops on a log with one hypothesis per prompt
(`tests/test_p0_gates.py::test_spread_is_reported_as_undefined_not_zero_below_two_rollouts`,
`::test_signal_script_refuses_a_one_rollout_log`).

**The real unbiased numbers** (80 stride-sampled pairs, card-independent, 3 rollouts each, gemma3:12b):

| metric | value | note |
|---|---|---|
| groups with a nonzero advantage | **5/80 = 6.2%** [CI 2.7–13.8] | vs 11.9% [5.2–25.0] stratified: the intervals overlap, stratification inflates but does not manufacture |
| rollouts with ≥1 verdict | **75/240 = 31.2%** | the first bottleneck is *applicability*, not saturation |
| prompts where **no** rule fires | **55/80 = 68.8%** | on card-independent prompts the rule set simply is not about most sentences |
| rollout diversity | 2.80 distinct of 3; similarity(greedy, sampled) = 0.842 | output varies; the rules do not see it |
| reward ties within pairs | **155/240 pairs** | on the stratified set 89/120 |

**Alignment direction is NOT established, and the earlier wording was too strong.** Concordance compares,
for each within-group pair whose rewards differ, whether the higher-reward rollout is also the one lexically
closer to the professional reference (0.5 = the reward ranks the pair independently of the reference):

| prompt set | decisive pairs | concordant / discordant | rate | exact p vs 0.5 |
|---|---|---|---|---|
| stratified (42 groups) | 10 | 2 / 8 | 20.0% [5.7–51.0] | 0.109 |
| unbiased (80 groups) | 9 | 6 / 3 | 66.7% [35.4–87.9] | 0.508 |

The sign flips between prompt sets and neither is significant, so the honest statement is: **the alignment
axis is currently unmeasurable at this rollout budget.** Gate **G31** FAILs, and it should — it demands
concordance ≥ 0.5 with ≥ 10 decisive pairs, i.e. it records "direction not established" rather than
narrating it away. What *is* established is the blindness: 89 of 120 (stratified) and 155 of 240 (unbiased)
pairs tie on reward.

**What replicates across both prompt sets is the per-rule gap sign for the anti-professional rules:**

| rule | stratified gap | unbiased gap |
|---|---|---|
| `LB_MIN04_negation_not` | −10.0pp | **−40.0pp** (ref violates 40%, policy 0%) |
| `LB_9789dfb15623` comparative | 0.0pp | −16.7pp |
| `LB_946a24dd25d6` possessive | −3.7pp | **+9.3pp** (policy violates 48.1% vs ref 38.9%) |
| `LB_MIN02_cond_if` | +44.4pp | 0.0pp (fires on 3 rollouts only) |

So `negation_not` is reliably anti-professional (measured twice), while `cond_if`'s big gap was a
small-support artifact (3 applicable rollouts) and `possessive` — the lowest-agreement certified rule — is
the one rule that shows a positive gap where it actually fires often (54 decided verdicts).

**Dropping the anti-professional rules lowers coverage**, which proves spread was never the objective:

| rule set (identical 126 hypotheses) | nonzero spread |
|---|---|
| 8 certified rules | 5/42 = 11.9% [5.2, 25.0] |
| 5 rules, negative-gap rules dropped | 3/42 = 7.1% [2.5, 19.0] |

Excluding them is a **correctness** lever (the gradient stops pointing away from professionals), not a
signal-density lever.

```bash
# unbiased corpus + honest coverage. NOTE: --rollouts must be >= 2 or spread is refused.
$PY scripts/p1_reward_smoke.py --breadth 80 --rollouts 3 --temperature 0.9 \
    --cards data/rules/mbg_cards_condv3.jsonl --reliability data/rules/reliability_condv3_fit.json \
    --quality artifacts/audit/rule_quality_condv3_heldout.json \
    --policy-endpoint http://127.0.0.1:11434/v1 --policy-model gemma3:12b \
    --rollout-log artifacts/p1/rollouts_gemma3_12b_breadth3.jsonl \
    --out artifacts/p1/reward_smoke_gemma3_12b_breadth3.json
$PY scripts/p1_signal_by_rule.py --rollout-log artifacts/p1/rollouts_gemma3_12b_breadth3.jsonl \
    --cards data/rules/mbg_cards_condv3.jsonl --reliability data/rules/reliability_condv3_fit.json \
    --quality artifacts/audit/rule_quality_condv3_heldout.json \
    --out artifacts/p1/signal_condv3_breadth3.json
# corpus targeted at CANDIDATE cues (candidates that are not cards yet), to buy decisive pairs
$PY scripts/p1_reward_smoke.py --cue-specs data/rules/screened_conditionals_all.json \
    --prompts-per-cue 6 --rollouts 6 ... (same cards/endpoint) ...
$PY scripts/screen_concordance.py --specs data/rules/screened_conditionals_all.json \
    --rollout-log artifacts/p1/rollouts_gemma3_12b_cue6.jsonl \
    --out artifacts/p1/concordance_screen_cue6.json
# alignment + spread for any rule subset on identical hypotheses (the paired test that removed the confound)
$PY scripts/p1_signal_by_rule.py --rollout-log artifacts/p1/rollouts_gemma3_12b_strat.jsonl \
    --rule-ids LB_MIN01_comp_that,LB_MIN02_cond_if,LB_MIN03_every_each,LB_9789dfb15623,LB_MIN05_than \
    --out artifacts/p1/signal_condv3_strat_pos5.json
```

Power note: within-group pairs scale as k(k−1)/2, so **rollouts per prompt buy quadratic power** while extra
prompts buy linear power. At 3 rollouts (3 pairs/group) most candidates yield 0–2 decisive pairs; at 6
rollouts (15 pairs/group) the same prompt count yields 5× the pairs. That is why the candidate corpus above
runs `--rollouts 6`.

### 8.4 Screening candidates by alignment, against the right null (measured 2026-11-27, evidence §16)

`scripts/screen_concordance.py` applies the alignment axis to **candidates** (not cards): agreement with
professionals on both halves, applicable groups, verdict-diversity rate, decisive pairs, concordance with
Wilson + cluster-over-groups CIs, exact binomial p vs 0.5, and a **placebo control** — same source cue,
same constraint kind, target forms replaced by unrelated tokens from the same cue-applicable slice.

**The null is not 0.5.** Token-F1-to-reference is a lexical proxy, so a constraint requiring (or forbidding)
any frequent target token can score concordant without encoding grammar. Measured pooled placebo
concordance across candidates ranges **0.14–0.83** (`while_durative` placebos 0.83, `pg_during_wär` 0.14).
A concordance number quoted against 0.5 is uninterpretable; the comparator is each candidate's own placebo
band (Fisher exact, `--min-placebo-pairs 10 --min-placebo-gap 0.1 --max-placebo-p 0.05`).

Power comes from cue-targeted prompts, not more of the same prompt set. On a log stratified for the
certified rules, each of the 46 candidates had 0–2 decisive pairs; selecting prompts by the candidate cue
with 6 rollouts (`--cue-specs … --prompts-per-cue 6 --rollouts 6`) raises applicable groups to 3–11 and
decisive pairs to as many as 20, since pairs scale as k(k−1)/2. Results (partial cue6 corpus, 72 groups):

| candidate | decisive pairs | conc | placebo conc | Fisher p | agreement fit / held-out | reading |
|---|---|---|---|---|---|---|
| `than` | 6 | 1.00 | 0.22 | 0.000 | 0.70 / 0.85 ✓ | beats placebo decisively, **but 6 < 10 decisive-pair floor** |
| `pg_government_gouf` | 5 | 1.00 | 0.35 | 0.007 | 0.95 / 1.00 ✓ | same: right direction, too few pairs |
| `pg_during_während` | 5 | 0.80 | 0.21 | 0.012 | 1.00 / 1.00 ✓ | same |
| `ability_can` | 19 | 0.95 | 0.62 | 0.006 | 0.63 / **0.43** ✗ | enough pairs, but it is not what professionals do |
| `comp_that` | 17 | 0.53 | 0.56 | 0.804 | 0.75 / 0.75 | indistinguishable from its placebo |
| `cond_if` | 12 | 0.00 | 0.30 | 0.033 | 0.83 / 0.81 | significantly **anti**-aligned — the rule whose gap measured +44pp |
| `pg_with_vill` | 9 | 0.00 | 0.49 | 0.004 | 0.96 / 0.95 | significantly anti-aligned |

That reading was the small-n trap again. The powered re-test on the shortlist corpus (5 cues x 16 prompts
x 6 rollouts = 78 groups, 446 hypotheses) is in `artifacts/p1/concordance_screen_shortlist.json`, and it
**kept none of those effects at the same sign and strength**:

| candidate | decisive pairs | conc | placebo conc | Fisher p | what happened |
|---|---|---|---|---|---|
| `pg_during_während` | 5 -> **51** | 0.80 -> 0.61 | 0.21 -> 0.49 | 0.012 -> **0.139** | no longer beats its placebo |
| `pg_government_gouf` | 5 -> **10** | 1.00 -> 0.20 | 0.35 -> 0.48 | 0.007 -> 0.108 | **reversed** to discordant |
| `cond_if` | 12 -> **26** | 0.00 -> 0.38 | 0.30 -> 0.60 | 0.033 -> 0.038 | now the **placebo** is the aligned one |
| `pg_with_vill` | 9 -> **17** | 0.00 -> 0.71 | 0.49 -> 0.45 | 0.004 -> 0.048 | flipped anti -> aligned; the only survivor, borderline |
| `than` | 6 -> 9 | 1.00 -> 0.67 | 0.22 -> 0.40 | 0.000 -> 0.168 | still thin: needs ~160 groups |

Two rules for the future, both now enforced by what the screen prints: **never quote concordance below
~30 decisive pairs** (at 5-12 pairs the 95% interval is [0.3, 1.0] while placebo bands sit at 0.2-0.6),
and **decisive pairs are capped by verdict diversity, not prompt count** -
`decisive ~= applicable_groups x diversity_rate x k(k-1)/2`, where `diversity_rate` (reported) is the share
of applicable groups whose verdicts differ across rollouts. `pg_during_während` has divR 0.56 (18 groups
enough); `than` has 0.06 (160 groups); the exclusion candidates in the 161-group cue6 corpus have divR
**0.00** and produced zero decisive pairs. A rule that rarely distinguishes two rollouts cannot be
alignment-tested at any sane budget - that is the cost model this axis was missing.

```bash
$PY scripts/p1_reward_smoke.py --cue-specs data/rules/screened_conditionals_all.json \
    --prompts-per-cue 6 --rollouts 6 --temperature 0.9 \
    --cards data/rules/mbg_cards_condv3.jsonl --reliability data/rules/reliability_condv3_fit.json \
    --quality artifacts/audit/rule_quality_condv3_heldout.json \
    --policy-endpoint http://127.0.0.1:11434/v1 --policy-model gemma3:12b \
    --rollout-log artifacts/p1/rollouts_gemma3_12b_cue6.jsonl \
    --out artifacts/p1/reward_smoke_gemma3_12b_cue6.json
$PY scripts/screen_concordance.py --specs data/rules/screened_conditionals_all.json \
    --rollout-log artifacts/p1/rollouts_gemma3_12b_cue6.jsonl --placebo 12 \
    --out artifacts/p1/concordance_screen_cue6.json
```

### 8.5 SFT warmup, and the policy stack as part of the measurement (measured 2026-11-28, evidence §16.6–16.7)

The warmup the plan claimed was empirically required is now executed:

```bash
PY_TRAIN=/raid/yewei/.venvs/gm-sft/bin/python      # torch 2.7.1+cu128, transformers 4.53.2, peft, bnb
MODEL=$(ls -d /raid/yewei/.cache/huggingface/hub/models--google--gemma-3-12b-it/snapshots/*)
CUDA_VISIBLE_DEVICES=<the freer card> PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  $PY_TRAIN scripts/sft_warmup.py --model "$MODEL" \
    --out artifacts/sft/gemma3_12b_condv3_lora --metrics artifacts/sft/sft_condv3_metrics.json \
    --epochs 2 --batch-size 2 --grad-accum 8 --lr 1e-4 --max-len 192
```

Measured: 2,163 of 2,183 rows trainable under `max_len 192` (median sequence 67 tokens, p99 192), LoRA
r16/α32 all-linear = **74.2M parameters**, 270 steps, loss **4.54 → 1.21**, **valid NLL 1.25**, and **7 of 8**
held-out generations contain a common Luxembourgish function word (gate G33 refuses an adapter that echoes
English, because such a policy scores −1.0 on every rule and the spread is zero by construction). One
generation pair shows what the warmup is for and what it does not fix:

```
ref: eisem Noper seng Kanner si richteg Schwäin!
gen: d'Kanner vun eisem Noper si e richtegen Hielemécher!
```

Luxembourgish, grammatically plausible, wrong lexeme — cue rules are blind to it.

**Then the base policy was re-measured in-process**, so the SFT comparison will not be confounded by the
serving stack (`--policy-local-model` / `--policy-adapter` / `--policy-quantize`, all stamped into the
artifact as `policy_stack`):

```bash
$PY_TRAIN scripts/p1_reward_smoke.py --breadth 80 --rollouts 3 --temperature 0.9 --max-tokens 96 \
  --cards data/rules/mbg_cards_condv3.jsonl --reliability data/rules/reliability_condv3_fit.json \
  --quality artifacts/audit/rule_quality_condv3_heldout.json \
  --policy-local-model "$MODEL" --policy-quantize 4bit --policy-model gemma-3-12b-it \
  --rollout-log artifacts/p1/rollouts_localbase_breadth80.jsonl \
  --out artifacts/p1/reward_smoke_localbase_breadth80.json
# and the same command with --policy-adapter artifacts/sft/gemma3_12b_condv3_lora for the warmed policy
$PY scripts/stack_replication.py --a artifacts/p1/signal_condv3_breadth3.json \
  --b artifacts/p1/signal_localbase_breadth80.json --labels ollama-GGUF,local-4bit \
  --out artifacts/p1/stack_replication_breadth80.json
```

On **80 identical prompts** (fingerprint `sha1:3525f3bfedb9b103:80` in both artifacts) the two stacks of the
same 12B family agree where they should and disagree where it matters:

| quantity | Ollama GGUF | HF 4-bit in-process | reading |
|---|---|---|---|
| rollouts reaching ≥1 verdict | 31.2% | 31.2% | identical |
| per-rule decided counts | 54/15/9/6/3/3/3 | 54/15/9/6/3/3/3 | applicability is a property of the **source** |
| advantage spread | 6.2% [2.7–13.8] | 5.0% [2.0–12.2] | same interval |
| pairs tied on reward | 155/240 | 178/240 | blindness reproduces |
| **per-rule gap sign** | — | — | **5/7; positive gaps replicate 0/2, negative gaps 2/2** |

So `LB_MIN04_negation_not` (−0.400 in both stacks) and the comparative rule (−0.167 / −0.333) are stable
**anti-professional** verdicts, while the "this rule can teach" verdicts (`possessive` +0.093 → 0.000,
`every_each` +0.333 → 0.000) are instance-specific noise at n = 3–54 decided rollouts. Gate **G34** records
this, and `stack_replication.py` refuses to compare artifacts whose prompt fingerprints differ — that
confound is what produced the fake 29.2% → 16.7% "regression" in §8.1.

**The warmed policy was then re-scored through the identical path**, and the answer is the opposite of the
hypothesis in the plan:

```bash
$PY_TRAIN scripts/p1_reward_smoke.py … --policy-local-model "$MODEL" \
  --policy-adapter artifacts/sft/gemma3_12b_condv3_lora \
  --rollout-log artifacts/p1/rollouts_localsft_breadth80.jsonl \
  --out artifacts/p1/reward_smoke_localsft_breadth80.json
$PY scripts/p1_signal_by_rule.py --rollout-log artifacts/p1/rollouts_localsft_breadth80.jsonl \
  --out artifacts/p1/signal_localsft_breadth80.json
```

| quantity | base 4-bit | + LoRA warmup |
|---|---|---|
| advantage coverage | 5.0% [2.0–12.2] | **2.5%** [0.7–8.7] |
| verifier coverage | 31.2% | 31.2% (applicability is a source property) |
| policy-minus-reference | +0.076 | **+0.089** (closer to professional usage) |
| identical-verdict rate of judgeable pairs | 89.3% | **94.7%** |

`p1_signal_by_rule.py` now reports that blindness directly (`pairs_total`, `pairs_no_verdict_on_either_side`,
`pairs_identical_verdicts`, `pairs_differing_verdicts`, `identical_verdict_pair_rate`), because it is the
quantity that decides whether *any* weighting can produce advantage: 65/75 (base, Ollama), 67/75 (base,
local), 71/75 (warmup) and 116/126 (stratified prompts) of judgeable pairs of **different** hypotheses
receive the same verdict vector. Training on professional labels removed the few deviations the cue rules
could see, so warmup is a **capability** lever (a gibberish policy scores −1.0 everywhere), not a
signal-density lever. See evidence §16.8.

### 8.3 Mining the policy's own errors: three families, zero new certified rules (evidence §15)

`scripts/mine_policy_gaps.py` mines candidates in two stages — pool statistics on the **fit half only**
(support ≥ 30, professional agreement ≥ 0.5, cue specificity `lift = p(form|cue)/p(form|cue absent) ≥ 2`),
then ranking by the policy-vs-reference gap measured on stored rollouts — and emits specs in exactly the
`data/rules/screened_conditionals.json` shape so the existing two-half screener consumes them.

| family | stage A | teachable after stage B | certified (two halves) | why it failed |
|---|---|---|---|---|
| single-token cue, required form | 155 | 4 | **0** | cues professionals obey are already obeyed by the 12B (saturated) |
| ordered pairs `t1 .* t2` | 0 | 0 | **0** | arithmetic: a multi-element constraint cannot clear an unconditional agreement floor of 0.65 |
| exclusion (`negate: true`) | 1,287 | 739 | **not shipped** | survivors are near-synonyms/frequency variants (`during→während`, `so→just`): reference imitation wearing a grammar label |

Guard added by a real bug: the first version stored hypotheses as `{text: token_set}`, so every policy
rate printed 0.00; the script now hard-stops when all policy rates are zero. The lift axis is load-bearing
too — an earlier corpus-only pass promoted `has → den` (a dative article with lift ≈ 1).

**The next mining criterion is concordance, not gap**: score candidates by whether their verdict
differences rank rollouts like the reference does (free offline once rollouts are stored).

---

## 9. Gates

```bash
$PY scripts/smoke_test.py --cards data/rules/mbg_cards_condv4.jsonl \
    --reward-cards data/rules/mbg_cards_condv4_reward.jsonl \
    --policy-endpoint http://127.0.0.1:11434/v1 --policy-model gemma3:latest
```

Current: **PASS=34 FAIL=3 WARN=16.** `P0 gate is GREEN only when every FAIL is cleared (WARN = measured
risk, report it).` Pass `--policy-endpoint`/`--policy-model`: without them the policy-dependent gates
change state and the tally shifts (measured 27/4 for an older card set).

Gate families:

- G1–G19 schema, retrieval, env, tools, dataset integrity, chrF discriminativeness
- G20/G23 split hygiene (no pair overlap; rule-level held-out excludes those rules)
- G21 trigger executability — **FAIL** (5/100 in regex form)
- G24 admitted applicability predicates — **FAIL** (26/87)
- G25 no prose/identifier in a regex slot
- G26 reward is reliability-weighted, not oracle-assumed
- G27 ≥1 rule with agreement ≥ 0.65 **and** discrimination ≥ 0.5 **and** not its own trigger
- G28 P1 reward signal measured on rollouts; **G28b WARN** advantage coverage < 50% (11.9% stratified)
- G29 reward weights inside the measured band
- G30 ≥1 reward rule with a positive policy-vs-reference violation gap (**PASS**: `cond_if` +44pp
  stratified, but see G34 — that positive gap did not replicate across stacks); **G30b WARN** advantage
  coverage on the stratified prompt set, with rollout diversity and verifier coverage printed next to it
- **G31 FAIL** reward-vs-reference gradient concordance < 0.5 (the honest reading: direction is *not
  established* — 20% stratified vs 62.5–75% unbiased, neither rejects the 0.5 null at 8–16 decisive pairs)
- G32 candidate constraints screened by **placebo-corrected** concordance (**WARN**: 1 of 46 clears every
  axis, and the screen prints `diversity_rate` + `groups_needed_for_decisive_floor` so an untestable
  candidate is visible rather than silent)
- G33 SFT warmup recorded and producing Luxembourgish (**WARN**: re-scored on the same 80
  prompts and the same 4-bit stack, and coverage went *down* 5.0% → 2.5% — warmup is a capability
  lever, not a signal one)
- G34 per-rule gaps replicate across serving stacks (**WARN**: positive 0/2, negative 2/2 — the
  anti-professional verdict is the stable one)
- G35 cue-based applicability has measured blind spots (**WARN**: missed-applicability upper bounds
  0.23–0.71 across the 8 certified rules; `scripts/cue_recall_probe.py` decomposes the pool into
  cue+form / cue-only / **form-only** / neither, and needs rule-union scope for multi-constraint cards)
- G36 structural (POS-lite) rules admitted through the same three-axis gate (**WARN**: 1 of 2 certified —
  `LB_POS_v1_forbidden`, provisional because its movement-discrimination CI straddles 0.5 — and the gate
  prints its **punitive** rate next to applicability: 0 violations in 166 policy hypotheses)
- **G43 PASS** the card set the **reward** path loads (`--reward-cards`, default
  `data/rules/mbg_cards_condv4_reward.jsonl`) is free of **measured** bad actors, and the removal count
  matches the evidence file. The filter is `grammetarl/cards.py::load_cards_for_reward`, driven by
  `artifacts/audit/reward_bad_actors.json` (8 removals at rate ≥ 0.80, n ≥ 30; 82.1 % unweighted
  professional penalty rate for the unfiltered 95-card set). It refuses an evidence file that removes
  nothing — that is what the p6 formal quarantine is now, and loading it would restore every bad actor
- **G40 WARN** pairwise negatives must beat a word-order placebo: they do not (delta −108 nats), so
  the pairwise route is closed under this criterion and no DPO run is reported for it
- **G39 PASS** grammar-defined pairwise negatives exist and are verified on both sides; the artifact
  prints `chosen_certified_unknown` vs `chosen_certified_satisfied`, so a one-sided card's pairs are
  never mistaken for certified-correct positives
- **G38 WARN** usable rules must carry a measured differential error rate: 1 of 9 positive on
  card-independent prompts, none prompt-level significant; per-log counts are recorded because a pooled
  n=23 can be three samples per stack
- **G37 PASS** a structural card detects the error it claims when the error is injected by movement
  (bite 0.887, false-bite 0.000 on 80 references) — this is what proves the zero RL signal is the
  *absence of the error*, not a broken detector
- **G36b PASS** a positional exclusion's *absence* stays one-sided evidence (verdict `unknown`). Regression
  guard for a retracted measurement: while that branch was decisive, a rule that violated nothing moved
  advantage coverage 5.0% → 21.2% by distinguishing "certified" from "not looked at"

Note: the trux env has no `ruff`, so lint runs on a machine that has it. Tests, the gate table and the
re-measurement scripts all run on trux.

---

## 10. Reproducing a certification from scratch (held-out protocol)

```bash
PY=/raid/yewei/.venvs/gm-lite/bin/python
CARDS=data/rules/mbg_cards_condonly.jsonl

# fit half -> reliability weights
$PY scripts/predicate_gated_audit.py  --cards $CARDS --rows 4000 --source-filter techgov_lu_en \
    --sample 0 --out artifacts/audit/condonly_fit.json
$PY scripts/build_reliability_table.py --audit artifacts/audit/condonly_fit.json \
    --out data/rules/reliability_condonly_fit.json

# measure on the other half, with the FIT weights only
$PY scripts/rule_quality_matrix.py --cards $CARDS \
    --reliability data/rules/reliability_condonly_fit.json --skip 4000 \
    --samples-per-rule 100 --perturbations 3 \
    --out artifacts/audit/rule_quality_conditional_heldout.json
```

Why it is written this way: an earlier `--skip` run silently re-printed the fit-half numbers from the
reliability table, which made a held-out run look better than it was. The matrix now **measures agreement
in-run**; the table is only a weight source. Compare fit vs held-out before calling a rule certified —
`LB_946a24dd25d6` moved 0.64 → 0.74 and the `-en` rule's discrimination moved 5.3% → 31.5%.

---

## 11. What is in git, and what is not

Tracked: code, `tests/`, card sets `data/rules/mbg_cards*.jsonl` (all generations, including
`mbg_cards_mined.jsonl`, the merged `mbg_cards_condv3.jsonl` and `mbg_cards_condv4.jsonl` / the two
structural cards `mbg_cards_poslite.jsonl`, the formally-clean export
`mbg_cards_condv4_formal_clean.jsonl` (92) and what the reward path actually loads
`mbg_cards_condv4_reward.jsonl` (87)), rule specs
(`data/rules/{source_conditionals*,screened_conditionals,policy_gap_candidates,manual_triggers,reliability*,poslite_card_map}.json`),
CC0 labels `data/processed/labeled_*.jsonl` (verified: 100% of rows in every one of them are CC0-1.0), and
the evidence JSON: `artifacts/audit/{precision_*,rule_quality_*,condonly*,condv*_fit,screen_*,
gated_cond*,violations_*,trigger_quality*,p3_lite_probe,poslite_cards_verification,
formal_quarantine,formal_defect_exposure,reward_bad_actors,gated_condv4_badactor,gated_condv4_rewardset_v2*}.json` plus
`artifacts/p1/*.json` (every smoke, alignment, mining, **cross-stack replication** and structural-rule
re-scoring report, including the negative ones and the retracted 21.2% coverage artifact from evidence §18.4)
and `artifacts/sft/*_metrics.json` (the warmup run: hyperparameters, loss curve, valid NLL, sample
generations).

Not tracked: raw OCR output, rollout logs (`*.jsonl` under `artifacts/p1/`), the **SFT adapters** under
`artifacts/sft/*/` and the 23 GiB base weights (both reproducible: `scripts/sft_warmup.py` + the tracked
metrics JSON), the built dataset splits
(`data/processed/gated_condv3/{train,valid,valid_rules_heldout}.jsonl` = 2,183 / 243 / 129 rows — rebuild
with the §6 command, they are derived from tracked labels + tracked cards), model caches, the Overleaf
clone in `paper/` (it has its own git remote; only push it when explicitly authorized), and `data/external/`
(48k rows with per-row licenses — regenerate with `scripts/fetch_external_pairs.py`, provenance in
`MANIFEST.json`). Because rollout logs are not tracked, any measurement that re-scores stored hypotheses
(§8.1, §8.2, alignment) must be re-run after regenerating rollouts with §8; the summaries that those runs
produced are tracked, so every number quoted in this file and in the evidence document is checkable.

Deeper documents:

| file | content |
|---|---|
| `P0_DATA_P1_EVIDENCE_2026-11-20.md` | the full session record, §1–18 (16.4 = the retracted concordance shortlist, 16.6 = the SFT warmup, 16.7 = cross-stack replication, 16.8 = the warmup re-scored as a signal *negative*, 17 = missed applicability, 18 = P3-lite structural rules and the retracted 21.2% coverage artifact), including every wrong claim and its correction (§10 is explicitly annotated "superseded by §11"; §14.4 supersedes the 29.2% headline; §15 supersedes "mine the policy's errors and the reward problem is solved") |
| `SMOKE_P0_BASELINE_2026-11-19.md` | the original P0 baseline gate run |
| `STATUS_REPORT.md` | earlier milestone status |
| `PRD_VERL_GRAMMAR_AGENT.md` | product spec for the verl agent side |
| `paper/research_plans/P1…P5*.md` | P1 card-to-verifier reward (main contribution), P2 turn-level credit, P3 rules-as-code, P4 curriculum/self-play, P5 benchmark transfer |

---

## 12. Known limitations and measured failure modes

1. **A rule that cannot bite is not a free win.** `LB_d121073f582e` (`^.*en$`-style plural check,
   discrimination 5.3%) supplied 2,041 of 3,981 checks and produced a beautiful **0.39% false-penalty
   rate**. With discrimination measured, the honest number for that card set is 14.9%, and with the
   quality gate on it is 28.9% over rules that actually constrain output.
2. **Possessor number is undecidable for 3rd-person plural.** LLB `their` admits both `är-` and `hir-`
   (`hirer Zäit`). Encoding the stricter claim manufactured false violations: 52.2% of the possessive
   rule's violations contain a possessive article of the *other* number. Fix: split into a decidable
   constraint (`our → eis-`) and a weakened one whose description states that number is **not** claimed.
   Held-out agreement 0.64 → 0.74 at n=1,180.
3. **False-satisfy.** A gibberish rollout earned **+1.0** because `\bmeng(en)?\b` matched the verb
   *mengen* ("to mean"), not a possessive article. `scripts/match_context_audit.py` quantifies why the
   obvious fix fails: of 1,603 professional possessive matches, 79.9% are followed by an uppercase token
   but **19.2% by a lowercase one**, because an adjective sits between possessive and noun
   (`eis elektronesch`, `sengem éischte`, `hire privaten`). Requiring a following capitalized noun would
   manufacture 19.2% false violations. Not fixable at surface level — this is the P3 morphology/POS
   argument, and the reason the MT term must stay in the composite reward.
4. **Surface patterns ≠ noun classes.** Two form-list defects found by the probe: `\bdäi\w*\b` matched
   `däischtere`, `\bsen\w*\b` matched `sent` ("sand"). Explicit paradigms
   (`\bmäi(n|en|em|er)?\b`) raised agreement 0.54 → 0.61 at n=1,968. A loose **condition** is just as
   damaging as a loose predicate: `\b\w+er\b` matched `after/under/number`, then `more [a-z]+` matched
   `more than` / `more or less` and collapsed comparative agreement 0.96 → 0.71.
5. **The perturbation probe had two bugs of its own** (found by running it): `_break_word` kept the stem
   while patterns end in `\w*` (so `hiren → hirxx5` still matched: 126/126 no-ops), and per-occurrence
   rules need **all** instances broken (405 of 1,968 possessive pairs carry 2+ possessors → `corrupt_all`).
   After fixing, the possessive rule's discrimination is 91.4% (`92.6%` in a different perturbation sample)
   — it was never vacuous, it simply disagrees with professional translations ~30% of the time.
6. **Retrieval is weak, and it is not on the current measurement path.** For
   `"Our children are taller than their parents."`, `main.py retrieve --top-k 3` returns the possessive
   rule plus two irrelevant phonotactics cards, all tied at score 0.336 — the comparative rule is not in
   the top 3. Measurement iterates named `--card-ids`, so nothing measured today depends on retrieval,
   but the agent's retrieve-tool path in a P1 rollout will hit this wall.
7. **Rule-level held-out was undefined at n=2 rules and is now defined.** With 8 certified rules,
   `build_dataset.py` holds out one whole rule (`LB_MIN03_every_each`, 129 pairs) — cross-rule
   generalization is measurable for the first time. At n=2 it silently produced an empty file, which is
   reported in evidence §13 rather than hidden.
8. **Judge cache is first-wins.** Appending a re-ask cannot overwrite an earlier judgment; delete the
   keyed line if a judgment must change.
9. **Interpretation attached to a regex bucket produces false findings.** Luxembourgish capitalizes every
   noun, so "article + capitalized token" is *not* a proper-name test (it matched
   `den Attentater` = the attackers). `violation_decomposition.py` therefore takes buckets as
   `NAME=REGEX` and adds no meaning.
10. **Coverage is not RL signal.** 2 → 8 certified rules: labels +61%, false-penalty −6.6pp, advantage
    coverage at most +4.2pp on identical hypotheses (§8.1). Saturated cues are good labels and useless
    advantages.
11. **A certified rule can be anti-professional in a reward.** `LB_MIN04_negation_not` (held-out agreement
    0.89) has a **−10pp** policy-vs-reference violation gap: professionals get penalised more than the
    policy. In GRPO that drags the policy away from professional usage. Gate G30 names these rules; the
    fix is to exclude them from the reward term while keeping them for labels/eval.
12. **Smoke comparisons are confounded by prompt selection.** `--prompts N` takes the first pairs whose
    reference decides a rule, so a new rule set changes the prompt set and a "regression" can be pure
    selection (§8.1). Use `--prompts-per-rule` and `scripts/p1_signal_by_rule.py` (paired, offline).
13. **Rates at n=24 need intervals.** 7/24 vs 4/24 is not a difference; both smoke scripts now emit
    `nonzero_spread_rate_ci95` (Wilson). At 42 groups the stratified rate is 0.119 [0.052, 0.25].
14. **Capitalization-dependent constraints are untestable in this harness.** `normalize_text`
    (`grammetarl/validator.py:82`) NFKC-normalises **and casefolds** before any pattern runs, so a rule
    that depends on a capital noun cannot be admitted; the admission test rejects it rather than letting a
    green number hide it.
15. **Orthographic variation is not modelled (scope note, not measured).** Constraints match the corpus
    spelling after normalisation; a policy that uses a different accepted spelling of the same word is
    scored as violating. No agreement number in this repo is spelling-corrected, and no number here quantifies
    how much of the disagreement that is — it is a known unmeasured source of noise, sitting next to the
    false-satisfy mode in item 4.
16. **Discrimination is 1.00 for every cue-type rule, so it certifies nothing there.** Screening reported
    `discrimination = 1.00` for all 22 mined candidates, including `both` (agreement 0.06) and `as_as`
    (0.08): corrupting a single-token target cue flips the check by construction. For
    `source_conditional` cue rules the certification therefore rests on agreement + non-tautology + support
    floors only; the missing axis is **applicability sensitivity** (does the constraint abstain when the
    *source* cue is removed?), not a target-flip test. Evidence §14.6.
17. **A group of one rollout cannot have spread, and a `nonzero_spread_rate = 0.0` read from such a run is
    arithmetic, not a measurement.** The first unbiased-prompt coverage number in this repo (0.0% over 140
    prompts) came from a corpus run with `--rollouts 1`. Re-measured at 3 rollouts per prompt: **6.2%
    [CI 2.7–13.8]**, with **68.8%** of card-independent prompts where no rule fires at all and only **31.2%**
    of rollouts reaching a verdict. Both scripts now null or refuse the metric below 2 rollouts. Evidence §15.1.
18. **Alignment direction is unestablished, not "wrong".** Concordance is 20.0% [5.7–51.0] (p = 0.109) on the
    stratified set and 66.7% [35.4–87.9] (p = 0.508) on the unbiased set: the point estimate flips sign with
    the prompt set and neither rejects the 0.5 null. What is solid is the blindness (89/120 stratified and
    155/240 unbiased pairs tie on reward) and the negative-gap rules that replicate across both sets
    (`negation_not` −10pp stratified, −40pp unbiased). Gate **G31** FAILs because the direction is not
    established; for *candidates* the axis is weaker still — screening 46 candidates on the stratified log
    produced 0–2 decisive pairs each. Evidence §15.6–15.8.
19. **Surface-cue mining is exhausted; the certification regime also excludes a whole constraint family.**
    Three mined families produced zero new certified rules (§8.3, evidence §15.3–15.5): required-form
    candidates are saturated on this policy, ordered-pair candidates cannot exist under an *unconditional*
    agreement floor (a multi-element constraint is satisfied by professionals less often than each element
    alone, so `t1 .* t2` cannot reach 0.65), and exclusion candidates degenerate into reference imitation
    (penalising `während` because professionals prefer `wärend` is a chrF term, not grammar). Fixing the
    second requires target-side conditional applicability, which is gameable by omission and would need an
    abstention penalty — deliberately not done here.
20. **The concordance null is the placebo band, not 0.5.** The alignment proxy is lexical (token F1 to
    the reference), so unrelated target-token constraints score concordant too: pooled placebo concordance
    measured 0.14–0.83 across candidates. `scripts/screen_concordance.py` therefore reports
    `placebo_pooled_concordance`, `placebo_gap` and a Fisher exact p, and rejects a candidate that is not
    ≥ `--min-placebo-gap` above its own placebos. Evidence §16.2.

21. **A positive per-rule gap is the least stable number in the pipeline.** On 80 identical prompts, two
    stacks of the same 12B family gave gap signs agreeing 5/7 times with a max move of 0.333, and **no**
    positive gap replicated (`possessive` +0.093 → 0.000, `every_each` +0.333 → 0.000) while both negative
    gaps did (`negation_not` −0.400 both, comparative −0.167/−0.333). Selecting rules *for training* by a
    single-instance gap is therefore unsupported; excluding anti-professional rules is supported
    (`artifacts/p1/stack_replication_breadth80.json`, G34).
23. **A certified cue rule can be blind on most of its own phenomenon.** Agreement is measured where the
    cue fired, discrimination is vacuous for cue rules, and non-tautology says nothing about recall, so the
    protocol certified eight rules whose missed-applicability upper bounds are 0.23–0.71 (evidence §17).
    Rule-union scope matters: `LB_946a24dd25d6` looks 0.80 blind per constraint and 0.23 blind per card
    (pinned by a test). The blind cell is the metric the next applicability design should be scored on.
24. **The warmed policy has been re-scored, and the warmup made the reward signal *worse*.** On 80 identical
    prompts through the same 4-bit in-process stack, advantage coverage went **5.0% → 2.5%** and the
    identical-verdict rate went **89.3% → 94.7%**, while policy-minus-reference improved (+0.076 → +0.089):
    SFT on professional labels moves the policy *inside* the cue rules' blind spot. Warmup is a capability
    lever (a gibberish policy scores −1.0 on everything), not a signal-density lever (§8.5, evidence §16.8).
    The local stack is also 4-bit because the cards are shared: one card had 3–9 GiB free at measurement
    time, so gradient checkpointing and NF4 are mandatory and `policy_stack` records it.
25. **An exclusion's "satisfied" is one-sided evidence, and treating it as reward manufactured a 21.2%
    coverage artifact.** The certified structural rule violated 0 policies and 0 professional references, yet
    admitting it moved advantage coverage 5.0% → 21.2% — the whole effect was *certified vs never looked at*
    (i.e. whether POS-lite happened to recognise a finite verb in that rollout). The validator now marks that
    branch vacuous (verdict `unknown`), G36b re-executes the check in every gate run, and condv4 ≡ condv3
    byte-for-byte afterwards (§5.3, evidence §18.4).
26. **The POS-lite instrument's recall bounds every structural rule, and the cost is now reported per rule.**
    Finite verbs are recognised only among auxiliaries and modals, so 4,318 of 11,981 in-play pairs (36%) are
    `instrument blind` and abstain; content-verb clauses are invisible. Constraints may not depend on the `U`
    tag, and a rule's blind count ships with it instead of being absorbed into its agreement number.
27. **Verb-second is not decidable at token granularity.** Measured agreement for "finite verb within two
    tokens of the clause start" is 0.528/0.491 — not because Luxembourgish V2 is weak, but because V2 counts
    *constituents* and my spans are punctuation-delimited token runs. Any future V2-style rule needs phrase
    structure; reporting 0.53 without that diagnosis would have refuted a real grammar rule with an
    instrument artifact (evidence §18.2).
28. **Bite rate is measured on synthetic errors, not on the policy's error distribution.** The 0.887
    sensitivity comes from moving a real hypothesis into the forbidden order. Whether this policy ever
    *produces* a V1 order error at a non-zero rate is a separate, measurable question, and if the answer is
    ≈0 the grammar term cannot teach that phenomenon to this policy (evidence §19.3).
29. **Injected negatives must not enter a GRPO group.** Advantage is computed over samples from the same
    policy; a hand-moved negative is not such a sample, so it belongs in a pairwise/DPO objective or a
    supervised warmup. Injecting them into a group and reporting the coverage rise would reproduce exactly
    the artifact retracted in §18.4 with a different label.
30. **Certified does not mean punishable, and a certified rule can be pure penalty.**
    `LB_POS_v1_forbidden` clears agreement, movement-discrimination and non-tautology, yet in the
    production path it decided 79 checks and penalised the professional reference in **79/79** while
    teaching nothing (0 violations in 707 policy hypotheses). The mechanism is the one-sided-evidence
    fix (§5.3): a positional prohibition has no `satisfied` branch, so inside a reward it can only
    subtract — and the certification measured agreement on a path that could still report satisfaction.
    No sampled axis catches this; the per-rule penalty load in the gated artifact does, which is why it
    is now printed (evidence §27.4).
31. **A quarantine that is only a report is not a quarantine.** The formal layer's unsatisfiability
    certificates sat in a JSON list nothing imported. Weighting happened to zero those cards, but the
    unweighted default path paid: two such cards alone penalise **44.0 %** of professional translations
    (penalty rates 0.945 / 0.888) and the unweighted 95-card reward penalises **82.1 %** of them. A
    negative certificate has to be applied where cards are selected, and the filter must distinguish
    *decidable* defects from "the formal layer has nothing to say" — otherwise it silently deletes most
    of the card set (evidence §26, §27.1–27.3, gate **G43**).

32. **An artifact that does not record its admission bar cannot reproduce itself.** The gated pipeline's
    headline false-penalty rate was published as 22.3 % while the README documented `--min-agreement
    0.65`; the artifact had been produced at **0.63** and recorded no thresholds at all. The bar decides
    which rules are admitted: `LB_946a24dd25d6` sits at agreement 0.636, so at 0.63 the run reports 8
    rules / 2,555 labels / 3,907 checks / 22.3 %; the 0.65 run once reported 7 / 1,336 / 1,934 / 16.5 %,
    which was produced by a stale reliability table and is superseded (see §7.1a and evidence §34) —
    nearly half the labels hinge on a bar that was not written down. Every gated artifact now writes a
    `protocol` block, and three artifacts exist so the difference is auditable rather than argued
    (evidence §30.5). Open question for the owner, not mine to settle silently: the published SFT dataset
    was built at the looser bar, so either reward admission is 0.63 or the dataset must be rebuilt at 0.65.
33. **A reason that gets retracted can silently restore what it removed.** Four cards were kept out of
    the reward by a formal unsatisfiability claim; the claim was retracted and the formal filter now
    removes zero cards. Had the loader kept pointing at that file, every bad actor would have come back
    with no error. Removals must be justified by a measurement that still exists, and the loader must
    refuse an evidence file that removes nothing (evidence §30.1–30.3).

---

## 13. Troubleshooting

| symptom | cause / fix |
|---|---|
| `AttributeError: 'VerificationReport' object has no attribute '__dict__'` in `main.py verify` | fixed here: the report dataclasses are `@dataclass(slots=True)` (no `__dict__`), so serialization uses `dataclasses.asdict`; guarded by `tests/test_p0_gates.py::test_main_verify_subcommand_emits_json` |
| `build-mbg` appears to hang | its defaults name a server on another machine (`http://10.6.32.16:8000/v1`); pass `--llm-endpoint` and `--llm-model` |
| `ModuleNotFoundError: grammetarl` from `grammetarl/training/*.py` | run with `PYTHONPATH=.` |
| Strata returns `content: null` | thinking model with too small a budget — always pass `max_tokens`, raise it |
| Trigger batches silently missing cards | ~45 s/card on the disk-backed MoE host after the machine move; use `--batch-size 3–4 --timeout 850` (400 s killed 3/13 batches silently once) |
| `0/292 applicable`, or a rule judging nothing | applicability genuinely absent (English marks no formality) → the rule is undecidable for `en→lb`; drop it from the machine-checked set rather than loosening the pattern |
| A gate passes on one pair | support floors: `--min-support 30 --min-tested 20` |
| Held-out numbers look identical to fit numbers | confirm the matrix is measuring in-run and `--reliability` points at the **fit** table |
| `pkill -f spark_worker.sh` kills the ssh session | pattern matches the ssh command line; use the bracket form `spark_[w]orker.sh` |
| a background run's log file "does not exist" for the first minute | `/raid` NFS visibility lag (~30–60 s) for files created by a detached process. `ps` shows the process immediately — do **not** relaunch because `ls`/`grep` found no log, that is how a job runs twice. Start with `setsid … < /dev/null & disown` and poll in a separate exec |
| a smoke metric "drops" after changing the rule set | probably prompt selection, not the rules (§12 item 12); re-score the stored rollout log with `scripts/p1_signal_by_rule.py` before believing it |
| `nonzero_spread_rate` jumps between runs of the same config | n is small: read `nonzero_spread_rate_ci95`, and use `--prompts-per-rule` so each rule gets its own groups |
| the gate tally differs from the README (e.g. PASS=27 FAIL=4 instead of 34/3) | the policy-dependent gates need the endpoint: run `scripts/smoke_test.py --cards … --reward-cards … --policy-endpoint http://127.0.0.1:11434/v1 --policy-model gemma3:latest` |
| a figure label says more than the test showed | verdict vocabularies are claims. `TEACHABLE (CI-separated)` was printed for rules whose prompt-level Fisher p was **1.0**, because a per-CHECK Wilson bound and a per-PROMPT Fisher test were collapsed into one word. They are separate verdicts now (`policy-favoured` = per-check only); never quote `policy-favoured` as significance |
| a model-written regex freezes the probe | pattern runtime is part of the input distribution once a model writes the pattern. `safe_hits` bounds every pattern/text-set (3 s) and reports a budget blow-up as a failed rollout; one candidate backtracked for **2 h 53 m** before that guard existed |
| a probe exits instantly and writes no artifact, looking like a timeout | stderr was redirected to `/dev/null`. Never silence stderr on a first run; an `UnboundLocalError` in a scoring branch is indistinguishable from a hang from the outside |
| `cd /path && cmd &` runs `cmd` in the wrong repo | shell precedence: `A && B &` backgrounds the whole list, so the `cd` happens in the subshell and later commands in that same line still run in the parent cwd. Use `git -C <path>` or `bash -c 'cd … && …'` |
| a documented command does not reproduce a published number | check the artifact's `protocol` block: the admission bar, quality artifact and reliability table are part of the measurement. Artifacts written before 2026-12-09 record nothing — `gated_condv4_rewardset.json` was produced at `--min-agreement 0.63`, not the documented 0.65 |
| a mined candidate looks great at stage B | check *which* sample estimated what: stage A (obligatoriness, lift) must be pool statistics on the fit half only, otherwise the held-out certification is measuring candidates that were selected on it. Mining from the ~100-pair rollout corpus alone gives lift≈1 junk (`has → den`) |

---

## 14. Roadmap as currently written

Four routes to a grammar gradient are **measured and closed** for the certified rule set (evidence
§13-22): corpus-average cue rules (saturated or anti-professional), mining the policy's own errors
(0 of 155 candidates certified), structural rules under GRPO (the policy never commits the error,
0/707), and pairwise manufactured negatives (a word-order placebo beats the grammar error by
-108 nats). Two instrument-side routes were then closed too: the POS-lite ceiling is not a lexicon
artifact (an independent UD tagger buys +0.010 coverage and costs 17.7pp of held-out agreement, §24),
and a weaker policy does not produce the structural errors either (§25). What is left, in the order
that the measurements imply:

1. **Decidable-layer work continues on the p6 branch** (`p6-lean-verified-grammar`). `\b` and
   `(?!` / `(?=` are now decided (16/16 source guards, §28). Still refused by name, and each needs a
   distinct mechanism: lookbehind `(?<=` / `(?<!` (the automaton carries no left context), anchors
   inside an assertion (`^`/`$` refer to the string edge), and nested assertions (obligation stack).
   `MAX_LOOKAHEADS = 4` is a stated resource cap, not a discovery.
   Card-level certificates are now **scope-aware** and far fewer: 15 sentence-scoped cards, 5 pair
   conflicts, **0** sound unsatisfiability certificates (§29) — the honest number, and the reason the
   reward filter must be re-expressed on measured grounds rather than on a theorem.
2. **Use the static verdicts, not just sample them.** The formal layer now reports, per card: dead
   pattern, unsatisfiable obligation, never-applicable guard, universal guard, pair conflict. Those are
   one-shot facts about the reward; the pipeline should consume them as filters (G41/G43 exist for
   exactly this) instead of re-estimating them with rollouts.
3. **A reward that can bite needs an error model, not more rules.** The pairwise negatives built in
   §21 are the asset; the §22 placebo says they must be scored against a *matched* control, so the
   open question is a contrast that is grammar-specific by construction (minimal pairs inside the
   construction the rule inspects, e.g. agreement/position edits rather than token shuffles).
4. **The P3 argument stands where it was always standing:** POS/constituent structure. Order rules are
   undecidable at token granularity (§18.2) and ~30% of finite verbs are invisible to frame induction
   (§23). Any next instrument step needs morphology or a real tagger, and §24 measured that a tagger
   alone does not buy the rule.
5. Plans P1-P5 (`paper/research_plans/`, not in this repo until the owner authorizes the push) record
   the same ordering: capability first (SFT is a capability lever, not a signal lever, §16.7), then
   instrument, then a gradient that survives a placebo.


| plan | one-line status |
|---|---|
| **P1** card-to-verifier reward | reward side measured end-to-end and found **not reward-ready**: advantage coverage 11.9% [5.2–25.0] stratified / **6.2% [2.7–13.8]** on card-independent prompts, where only 31.2% of rollouts get any verdict at all; gradient concordance is **not established** (20% vs 67% across prompt sets, both p > 0.05; G31 FAIL). The certified set is a working **label and evaluation** asset (2,555 CC0 pairs, rule-level held-out now defined), not yet a training term |
| **P2** turn-level credit | blocked on P1 having a non-degenerate signal |
| **P3** rules as code (morphology/POS engine) | **P3-lite executed** (§5.3, evidence §18): POS-lite probe + `pos_conditional` kind; one structural rule certified with real applicability (11,981 governed pairs, agreement 0.993, movement discrimination 0.537) that punishes nobody, one just below the bars, and the verb-second hypothesis shown to be **undecidable at token granularity** (needs constituents). P3 remains the strongest case in the project, now with a requirements document: FINITE recall (36% of in-play pairs are instrument-blind), constituent spans, and an error model |
| **P4** curriculum / self-play | not started |
| **P5** benchmark transfer | not started |

The previously stated next step — "card coverage, not reward tuning" — is **falsified**: coverage went 2 → 8
and advantage coverage did not follow. Its successor ("mine rules from the policy's own errors") is now
also **executed and largely falsified**: three candidate families mined with
`scripts/mine_policy_gaps.py` produced zero new certified rules (§8.3, evidence §15). The next concrete
steps, in order of measured payoff:

1. **Fix the instrument before the next rule.** POS-lite sees a finite verb in only about two-thirds
   of the pairs its own rules govern (4,318 of 11,981 blind before the shipped verb lexicon; the blind
   rate is now **32.6%** and is reported per rule as a first-class number), and verb-second is
   undecidable without constituents. A better finite-verb recall and clause/constituent spans are the
   two prerequisites for any structural rule to be more than a verifier curiosity.

   **Four routes to a grammar gradient are now measured and closed** for the certified rule set:
   corpus-average cue rules (saturated or anti-professional, §13–16), mining the policy's own errors
   (§15), structural rules under GRPO (the policy never commits the error, §19–20), and pairwise
   negatives with manufactured errors (no grammar-specific margin, §22). Two are not closed: raising
   instrument recall so a rule can find an error class the policy *does* produce, and the P6/Lean
   decidable layer, which never depends on sampled error rates.
2. **Ask the punishability question directly.** The cue rules punish but are saturated; the certified
   structural rule is applicable and discriminating but violates 0 policies and 0 references on the unbiased
   set. If no rule violates a non-trivial fraction of *policy* hypotheses, the reward needs an error model
   (perturbed/minimal-error hypotheses, or a weaker policy) rather than a better grammar. This is now a
   measurable gate: G36 prints applicability next to punitive rate.
   **Resolved by the bite experiment (evidence §19.2, gate G37):** the detector is fine — sensitivity 0.887
   with a 0.000 false-penalty floor on professional references — the policy simply does not make the error.
   So the reward needs an **error model**, and the concrete cheap one is structure-error negatives for a
   pairwise/DPO-style objective or a supervised warmup (NOT a GRPO group: see limitation 29). Scoring a
   larger rollout corpus for the card's *spontaneous* violation rate is the measurement that decides
   whether this phenomenon is teachable to this policy at all. **Answered: it is not teachable to this
   policy as it stands** — the card's spontaneous violation rate is 0/707 on card-independent prompts and
   9/1,295 on cue-targeted prompts, against a professional rate of 0/288 (evidence §20, gate G38).
   **Error model now BUILT** (evidence §21, gate G39): 4,808 grammar-defined preference pairs for the
   certified structural card, in `data/processed/grammar_pairs/` (regenerable from the tracked pool +
   cards). The artifact records the asymmetry: for an exclusion card the chosen side is `unknown`, never
   `satisfied`, so those pairs are certified by the CONTRAST only — which is exactly why they belong in a
   pairwise objective and not in a GRPO group.
3. **Change the mining criterion from gap to concordance.** `gap > 0` says the policy differs from the
   reference; it does not say the rule ranks rollouts the way the reference does. `scripts/p1_signal_by_rule.py`
   now emits per-rule alignment offline, so thousands of candidates can be screened against stored rollouts
   with zero model calls, and G31 is the gate that the winner must clear. On the unbiased 80-prompt set
   concordance is now 0.625 [0.306–0.863] (base) and 0.75 [0.301–0.954] (warmup) — above 0.5 for once, but
   with 16/8 decisive pairs the null is not rejected, so G31 stays FAIL.
2. **Exclude negative-gap rules from the reward term** (keep them as labels/eval features) — a correctness
   lever, not a density lever: it lowered spread 11.9% → 7.1% on identical hypotheses while removing the
   pull away from professional usage (§8.2, G30).
3. **SFT warmup — executed *and re-scored*, and it is a capability lever only** (§8.5, evidence §16.8):
    loss 4.54 → 1.21, valid NLL 1.25, 7/8 generations in Luxembourgish — but on the same 80 prompts and the
    same stack, coverage fell 5.0% → 2.5% and the identical-verdict rate rose 89.3% → 94.7%. Imitation on
    professional labels removes the deviations cue rules can see. Any RL that wants cue-rule signal must
    start from a policy that still deviates, and SFT should be sized for capability, not for closeness.
    Surface cues are
   saturated for a competent 12B generalist; the regime where grammar checks bite is one whose errors are
   grammatical rather than stylistic. This is now the highest-value unstarted experiment.
4. **P3 (morphology/POS)** moved up: it is the only remaining route to teachable surface rules — verb
   position, agreement, and the possessive+adjective construction are invisible to token-pattern checks, and
   order-type constraints cannot be certified at all under the current unconditional agreement floor.
5. Statistical power: ≥6 prompts per rule and ≥3 rollouts, and read the CI, not the point. Within-group
   pairs scale as k(k−1)/2, so **rollouts per prompt buy quadratic power** — at 3 rollouts most candidates
   give 0–2 decisive pairs, at 6 they give 5× more from the same prompts (that is why the candidate corpus
   runs `--rollouts 6`). For alignment specifically, n = 9–10 decisive pairs means ~10× more pairs before a
   20%-vs-80% difference can be called a result.
