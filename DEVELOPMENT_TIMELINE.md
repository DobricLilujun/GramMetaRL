# Development timeline, requirements, and implementation record

Auto-compiled on 2026-12-02 from `git log` (67 commits), the tracked artifacts, and the gate table —
not from memory. Every number below names the artifact or gate that produced it; if an artifact is
missing the claim is marked `regenerate`.

| | |
|---|---|
| Repo / branch | `/raid/yewei/projects_yewei/GramMetaRL` @ `main` = `c21218c` |
| Formal branch | worktree `../GramMetaRL_p6` @ `p6-lean-verified-grammar` = `76dd5bd` (merged main in) |
| Language pair | en → lb (Luxembourgish) |
| Card set | 95 cards, `data/rules/mbg_cards_condv4.jsonl` |
| Scripts / tests / gates | 43 scripts · 60 tests (`tests/test_p0_gates.py` 58) · 52 gate ids |
| Gate tally (main) | **PASS=33 FAIL=3 WARN=16** (FAIL = G21, G24, G31 — all recorded blockers) |
| Gate tally (p6) | PASS=31 FAIL=7 WARN=17 |

---

## 1. Timeline (git-anchored, one row per question asked)

| # | Dates | Commits | Question | What was built | Verdict (measured) |
|---|---|---|---|---|---|
| 0 | 07-14 → 11-18 | 6 | Can we extract grammar cards from a PDF and check them? | `llm_extract`, `schema`, `validator`, `index`, agent env, verl-optional entry points | scaffolding; no measurement yet |
| 1 | 11-19 → 11-20 | 4 | Is the pipeline honest end-to-end? | gate harness `smoke_test.py` (G1–G9), salvage truncated JSON, thinking-server client fix | G5c must run the real verifier, not raw `re`; degenerate `src==tgt` dropped |
| 2 | 11-21 → 11-23 | 6 | Do we have licensed sentence-level data with rule labels? | `data_sources/external_pairs.py` (48,436 pairs, license per row), `pilot_rule_tagging`, rule-level split | **G12 solved**; gold_rules come from the verifier, not a model |
| 3 | 11-23 | 4 | Can a constraint abstain? | three-valued verifier (applicability predicate, `unknown`), verdict-based reward | 51.7% label-rate claim corrected; G24 added |
| 4 | 11-23 | 7 | Are the compiled constraints any good? | `audit_constraint_precision` (judge-cache replay), repair + recompile passes, offline applicability judge | violation rate 63.8%→46.4% after repair; **exclusions are one-sided evidence**; undecidable kinds abstain |
| 5 | 11-24 → 11-26 | 7 | Does triage cost coverage? | triage, precise subset, `reliability.py` (weight = clamp(2p−1,0,1)) | violation rate 55.0%→34.4%; **false penalties 52.9%→25.1%** weighted; G26 |
| 6 | 11-26 | 9 | Can a predicate be trusted at all? | `compile_triggers`, `validate_triggers`, hand-authored triggers | LLM-compiled predicate **P=0.041** vs hand-authored **0.347**; G21/G24 still FAIL |
| 7 | 11-26 | 3 | What decides a rule's quality? | **three axes**: agreement × discrimination × non-tautology (`rule_quality_matrix`), support floors | the "0% false penalty" rule was **VACUOUS** (5.3% discrimination); G27 |
| 8 | 11-26 | 3 | Can applicability come from the SOURCE? | `source_conditional` kind (guard on the English side, abstain otherwise) | comparative rule first to pass all three (0.96 / 59.3%); **0.39% FP was Goodhart → honest 14.9%** |
| 9 | 11-26 | 3 | Why does the possessive rule disagree with professionals? | `violation_decomposition` (buckets = regex arguments, no interpretation) | form-list error, not design error; **held-out certification 0.64→0.74** |
| 10 | 11-26 | 2 | Does the reward produce an RL signal at all? | `p1_reward_smoke` (GRPO inner loop, no verl) | capability wall first: 3 of 5 local models emit gibberish → **SFT warmup empirically required**; G29 weight band |
| 11 | 11-27 | 1 | Is the repo usable by someone else? | README rewritten as operating manual | 3 of my own README numbers corrected by re-reading artifacts |
| 12 | 11-27 | 1 | Is rule *count* the bottleneck? (`H1`) | `screen_source_conditionals` (fit + held-out halves), 6 mined rules → 8 certified | **H1 falsified**: 2→8 rules moves coverage ≤ +4.2 pp; `negation_not` is **anti-professional** (−10 pp) |
| 13 | 11-27 | 1 | Can we mine the policy's own errors? | `mine_policy_gaps` (3 families) | 155 → 4 teachable → **0 certified**; ordered pairs structurally impossible under the floor; G31 |
| 14 | 11-27 → 11-28 | 4 | Is the reward's ranking concordant with professionals? | `screen_concordance` + **placebo control** + power analysis | concordance null is **not 0.5** (placebo 0.14–0.83); **2 of my own numbers retracted**; G32 |
| 15 | 11-29 | 3 | Does SFT warmup create signal? | `sft_warmup` (LoRA r16 on 2,163 rows), `local_policy` (4-bit), same-prompt cross-stack replication | **warmup lowers signal**: coverage 5.0→2.5%, identical-verdict 89.3→94.7%; **positive gaps replicate 0/2**, negative 2/2 (G34); cue rules blind on **23–71%** of their own phenomena (G35) |
| 16 | 11-29 | 1 | Can structural (word-order) rules be certified? | `poslite` tagger, `pos_conditional` kind, two perturbation geometries | **certifiable** (0.993 agreement, 11,981 pairs) — and the apparent 21.2% payoff was **an artifact, retracted** (one-sided evidence); G36/G36b |
| 17 | 12-02 | 1 | Is the detector broken or is the error absent? | `structural_bite_probe`, corpus-induced verb lexicon (selected on held-out agreement) | detector **bites 0.887**, false-penalty **0.000** → the policy never makes the error; G37 |
| 18 | 12-02 | 1 | Which rules can teach THIS policy anything? | `rule_teachability_table` (9 corpora, prompt-level Fisher, regimes never pooled) | 1 of 9 positive (`cond_if` +0.257, p=0.282); 3 nothing-to-teach; `LB_POS_v1_forbidden` **0/707**; G38 |
| 19 | 12-02 | 1 | Build the error model | `make_structure_negatives` + shared operator `grammetarl/rewrites.py` | **4,808 CC0 pairs** at 95.6% admission; operator punctuation bug fixed (bite 0.887→**0.981**); G39 |
| 20 | 12-02 | 1 | Do those pairs carry grammar or fluency? | `pairwise_placebo_control` (identity / shuffle / error), `dpo_structure_pairs` | **shuffle rejected 3× harder** (+158.5 vs +50.2 nats) → route closed; DPO smoke: pair-acc 0.999, no headroom; G40 |
| 21 | 12-02 | A+B | Raise instrument recall / open the decidable layer | paradigm completion in `poslite_lexicon_ab`; **main merged into p6**, `analyze_applicability` | **frame induction saturated** (~70% finite, +0.001 from paradigm); p6 now ingests condv4 and finds **3 provably unsatisfiable reward-active cards** (G41 FAIL); 16 guards undecided — blocker is `\b` in the formal fragment |
| 22 | 12-04 | Route (a), both halves | Can a better instrument or a weaker policy create the structural error? | `scripts/pos_tagger_ceiling.py` + spacy UD in a separate venv; Ollama weak-policy probe; capability floor first-class in `rule_teachability_table` | **closed twice**: UD tagger buys +0.010 coverage and *costs* 17.7pp of held-out V1 agreement; `gemma3:latest` governs 149 hypotheses with **0** violations, `qwen2.5-3b` is capability-limited (floor 0.104) so its 0 is an abstain |
| 23 | 12-04 | Formal layer → reward path | Make the negative certificates bite, and price the filter | `\b` in the formal DFA + differential proof; `quarantine_unsatisfiable_cards.py`; `load_cards_for_reward` + gate **G43**; `formal_defect_exposure.py`; `per_rule_penalty_load` in the gated artifact | 3 pre-existing formal defects found by implementing `\b` (search suffix loop, `(?:`, `+`=`*`), guards 0/16 → **15/16**; exposure measured: 2 unsatisfiable cards penalise **44.0%** of professionals; and a **certified** rule (`LB_POS_v1_forbidden`) turned out penalty-only (**79/79** professional penalties, 0 teachable) → reward set 91 cards, FP 23.7% → **22.3%** |
| 24 | 12-07 | Close the last fragment gap | Decide `(?!` / `(?=` so the guard layer is complete | `LookaheadNFA`: assertion progress folded into the state `(q, obligations, pw)`; resolved inside `closure/raw_step/final_states` so every decision procedure stays single-sourced; 25 new tests | guards **16/16** decidable (`never_applicable=[]`, `unguarded=[]`); constraints ok 57→**60**, formalizable cards 31→**32**; **123,000** differential checks vs `re.search`, **0** disagreements; two semantics bugs found by testing (sub-automaton must be re-rooted and compiled without the search wrapper; `final_states` must close with END as non-word right context); remainder refused by name: `(?<=`, anchors inside a test, nesting |
| 25 | 12-07 | Retract a formal 'theorem' | Check whether the unsatisfiability certificates agree with the verifier that actually runs | Replay every 'no string satisfies it' verdict against real targets in the quarantine filter; make the card-level obligation scope-aware (token-scoped constraints are lifted, not intersected); `compile_pattern` normalises anchors; `build_alphabet` refuses a missing pairs file | 3 'provably unsatisfiable' cards -> **0** sound certificates (2 were a `level` split with the verifier, 1 was `adjective_suffix == '-em'`, source code); pair conflicts 15 -> **5**; a bad `--pairs` path had silently condemned **21 live rules** with exit 0; p6 tests **108 passed** |
| 26 | 12-09 | Re-ground the reward filter in measurement | A retracted formal reason must not be what keeps a bad card out | `scripts/reward_bad_actors.py` measures every card's penalty rate against the professional references it decides; 8 cards removed at rate ≥0.80 / n≥30 (rates 0.863–1.000), reward set 95→87; `load_cards_for_reward` refuses a missing evidence file **and** one that removes nothing (the p6 quarantine's current state); empty-pattern constraints abstain instead of reporting a violation (measured as a no-op: reproduces the published number bit-exactly); and the real finding — the published 22.3 % was produced at `--min-agreement 0.63` while the README documented 0.65, so artifacts now carry a `protocol` block: at 0.65 it is 7 rules / 1,336 labels / **16.5 %** FP (evidence §30) |
| 27 | 12-10 | Make relevance a selection criterion; keep both bars first-class | A pattern that never matches real text is invisible to every sampled axis, and both admission bars had to stay measurable | `scripts/relevance_audit.py` (target firing + source-guard firing + `not_measured` rows); `reward_bad_actors.py` class 3 with 2 new classes in `MEASURED_BAD_ACTOR_CLASSES`; gate **G43b**; datasets built at both bars | Reward set 87 → **81** (14 removals over the full 8,972-pair pool: 9 bad actors + 4 inert obligations + 1 toothless guard). **Measured effect on the published label path: ZERO** - both bars reproduce bit-exactly (1,336/1,934/0.16457… and 2,555/3,907/0.22293…), so this is hygiene for the unweighted reward, not a quality claim. Sample 4,000 → 8,972 moved removals 8 → **14** and the headline rate 82.1 % → **76.5 %**; a card deliberately watch-listed at n=27 crossed the bar at n=70. The audit had its own hole: `source_conditional` stores patterns in `values`, so the 6 corpus-mined rules carrying half the labels were never measured; fixed, plus a `live` tally that had been folding 33 `not_measured` rows into 'live' (84 live of 89 measurable, `dead_source_guard=0`) (evidence §31-32) |
| 28 | 12-12 | Measure the rule-program (P6.2b) line before training anything | The four closed translator routes all needed the policy to commit an error; a program reward does not - so is it non-degenerate? | `scripts/p62b_program_spread.py` (four axes: examples / held-out positives / corpus **band** / minimal negatives; length cap; `safe_hits` wall-clock guard; `prompt_fingerprint`), `scripts/p62b_reward_consistency.py` (split-half re-scoring, zero model calls), gate **G44** | **Fifth closure.** 204 programs × 2 stacks (identical prompt fingerprint): 4-6 admitted; binary spread **0.0-5.9 %** vs the translator's 6.2 % [2.7-13.8]; admission is **all-or-nothing per card** (32-33 of 34 cards yield nothing) so every GRPO group has zero advantage; graded spread (17.6-38.2 %) is not rescued by consistency - Kendall tau is **undefined on 32/34 cards** because the graded rewards are all zero. Three gaming modes found in my own oracle first (example-copying; an admitted `cf=0.000` inert obligation; sentence-only scoring, which fails 27 % of anchored programs) - fixing the level convention does **not** change the verdict. One model regex backtracked for **2 h 53 m**, so every pattern/text-set is now budget-guarded. Binding failure: the model's regex does not match the examples printed in its own prompt (140/204) (evidence §33) |
| 29 | 12-13 | Ask whether relevance should move the reward weights | The answer was sharper: the weights were measured by a verifier that no longer exists | `scripts/reliability_staleness_check.py` re-derives every positive weight with the running verifier (strided sample, ≥50 checks before a delta counts); `build_reliability_table.py` gains a relevance gate, a `--min-weight-support 30` floor, refusal of the pre-one-sided-fix agreement artifact, and `--from-current-scan`; gate **G45** | **7 of 22** positive weights decide nothing today; 11 of 22 fail a 0.15 tolerance. Named: `LB_20ad587cbb47` weight **0.8857** earned on 31 absence checks that no longer certify (it decides 0 of 8,972 now) and `LB_POS_v1_forbidden` weight **0.9838** from an agreement of 0.993 measured before the one-sided fix (today it decides 79 and violates **79/79**). Two silent bugs of mine in the fix: a missing `continue` made a refused row inherit the *previous* card's statistics, and a prefix-instead-of-stride sample made a table built minutes earlier look stale. **The headline moves**: with the current verifier the possessive rule measures 0.6965 at n=1,973 (was 0.6361 at n=793), so the 0.63-vs-0.65 bar question was an artifact — both bars now give the same **8 rules / 2,555 labels / FP 0.22294 (weighted 0.23486)**, and the paper's 1,336/16.5 % figure is corrected back (evidence §34) |
| 30 | 12-15 | **Retract my own rule-program closure** | Testing the last untried lever by removing the model, then auditing the oracle that produced the negative | `scripts/p63_template_oracle.py` (mechanical enumeration, no model), `p63_own_pattern_control` (score each card's OWN pattern), `scripts/oracle_axis_calibration.py` (sweep the ceiling against two named anchors), `scripts/applicability_sensitivity.py` (4th axis), cluster bootstrap on discrimination, static regex blow-up refusal; gates **G46**, **G47**; G44 relabelled RETRACTED | **The closure was my instrument.** `max_corpus_fire=0.05` rejected the three-axis-certified comparative rule for firing on **11.4%** of professional sentences — frequency is coverage, the property a reward needs. The oracle admitted **1 of 34** of its own source rules. Calibrating between named anchors (certified must pass @0.114; measured-vacuous `LB_d121073f582e` must fail @0.812) gives a plateau at 0.15–0.30; at 0.20 the same stored programs give **32.4% [19.1-49.2]** advantage spread on **515 decisive pairs** vs 11.8% under the bad ceiling. Positive result: the 4th axis — destroy the SOURCE cue — is passed by **10/10** measurable source-conditional rules (98–100% abstain), the only axis that judges them. Card-set defect reported as **19/34** — **corrected in row 31 to 6**, and even that was mostly my axis, not the cards. My blow-up guard was itself miscalibrated (refused 18.9% of programs and 3 production patterns) — same error, same detection method, now asserted at 0 card patterns (evidence §35) |
| 31 | 12-15 | Correct my own card-set claim; find the real defect | I had reported 19/34 cards failing their own examples axis — trace it before believing it | `scripts/card_example_consistency.py` (any-of coverage, notation stripping, junk detection by measurement, repairs gated by the §35 ceiling with exact rollback) | **19/34 was my axis, three times over**: ALL-OF instead of ANY-OF (genuine misses 6, not 19); discarding examples that merely carry book notation (`mäi(n)`, `hiertF`, `ech / mech / mir`, `...`) which inflated a defect class of 13 cards; and demanding a card cover its own **contrast set** (the informal `du/de/dech` that a polite-address rule exists to exclude). Stopped before a fourth heuristic: any rule separating those correctly would be fitted to these cards. Verdict is about the **axis, not the cards** — book examples cannot gate a card; `examples_unreliable` is a flag, never a retirement. One card retired on a criterion that never names it: specificity-free pattern matching >50% of unrelated professional sentences (`den|en`, fires **91%**, rule is loanword gender) → reward set 81→80. **My own repair rejected by my own instrument**: the proclitic alternative I wrote fires at **0.385** (> ceiling 0.20, rolled back); the accepted one fires at 0.101. **Real defect found**: `normalize_text` never folded typographic quotes and the CC0 pool uses U+2019 exclusively — **4,420 `’`, zero ASCII `'`, 37.5% of sentences** — so every literal-apostrophe pattern (all elision: `d’KI`, `d’Méiglechkeet`) silently matched nothing; I nearly wrote “proclitic absent from this corpus”. Folded. Effect measured: decided checks 28,100→**32,058** (+14.1%), certified set **unchanged (8)**, headline **bit-identical**. G45 self-activated on the pre-fold weights (`validator_sha256` mismatch) → weights rebuilt as `reliability_condv4_v3.json`, **0 stale**. Two tooling bugs: G45 emitted twice; a gate crashed the whole table with `KeyError` (gates must never kill the run checking them) (evidence §36) |

### Gantt (each block = a phase, not calendar-exact)

```
07-14      11-19   11-23        11-26           11-27-28        11-29        12-02   12-04
  |          |        |            |                |             |            |        |
  P0 ████ scaffolding (extract/schema/validator/agent env)
             P1 ████ gate harness + extraction honesty
P8 ██████ instrument ceiling closed, \b + formal filter into the reward path
                    P2 ███████ licensed data + three-valued verifier
                              P3 ███████ precision/triage/reliability/source_conditional
                                       P4 ███ three-axis certification + held-out protocol
                                          P5 ██ SFT warmup + P1 reward smoke
                                                 P6 ██████ coverage≠signal, error mining, concordance+placebo
                                                            P7 ████ warmup re-scored, cross-stack, P3-lite
                                                                       P5+ ██████ bite → teachability → error model → placebo close → A+B
```

---

## 2. Requirements → implementation → evidence

| Requirement | Where | Gate | Evidence | Status |
|---|---|---|---|---|
| External data licensed + provenance per row | `grammetarl/data_sources/external_pairs.py` | G12 | `data/external/pairs_en_lb.jsonl` + `MANIFEST.json` | done |
| Verifier may not guess: abstain, never fabricate | `grammetarl/validator.py` | G10a/b, G13 | three-valued invariant tests | done |
| Exclusions cannot certify "satisfied" | `validator` (absence branch → vacuous) | G36b | one-sided test + probe re-run every gate | done |
| Reliability weighting (coin-flip rules weight 0) | `rewards/reliability.py` | G26 | `data/rules/reliability_condv4.json` | done |
| Grammar never the whole reward | `configs/reward/grammar_reward.yaml` | **G29 load-bearing** | 0.45 / 0.30 / 0.10 / 0.10 / 0.05 | done |
| Rule-level held-out must exist | `build_dataset --out-dir` | G20 | `gated_condv3` (train 2,183 / valid 243 / heldout-rules 129) | done (undefined at n=2, reportable) |
| Certification = agreement + discrimination + non-tautology + support floors | `rule_quality_matrix`, `make_poslite_quality` | G27, G36 | `artifacts/audit/rule_quality_*.json` | done |
| Perturbation geometry must be named | `p3_lite_probe`, `verifier_discrimination`, `rewrites` | G37 | adjacent-swap 0.007–0.045 vs movement 0.13–0.54 | done |
| Instrument identity is a property of the checkout | `poslite.load_shipped_lexicon` at import, `LOADED_LEXICON` | test | `data/rules/poslite_verb_lexicon.json` (32 types) | done |
| Statistics: Wilson CI, cluster/prompt-level tests, never quote n<30 concordance | `p1_*`, `screen_concordance` | G31, G32 | CI fields in every p1 artifact | done |
| Prompt-selection regimes never pooled | `p1_reward_smoke --prompts-per-rule / --breadth` | G30b | `strata` in teachability artifact | done |
| Replication before ranking | `stack_replication`, `prompt_fingerprint` | G34 | `stack_replication_breadth80.json` | done |
| Injected negatives must not enter a GRPO group | `make_structure_negatives` docstring + limitation 29 | G39 | `data/processed/grammar_pairs/` | done |
| Fluency confound must be controlled | `pairwise_placebo_control` | **G40** | `pairwise_placebo_control.json` | done |
| Decidable defects in the reward path | p6 `formal/card_analysis`, `admission` | G41 (p6) | `artifacts/lean_condv4/analysis.json` | **FAIL by design = blocker recorded** |
| Kernel-checked certificates, not Python claims | p6 `lean_pilot` + lean 4.15.0 | G42 | `lean_cases=8 kernel_pass=8 kernel_fail=0` | done |
| GPU/heavy compute off-host | machines documented in README §2 | — | see §4 here | blocked from trux (no route) |

---

## 3. Gate families (52 ids, grouped by what they protect)

| Family | Gates | Protects |
|---|---|---|
| honesty of the verifier | G5b/c/d, G10a/b, G13, G13b, G36b | no fabricated drafts, abstention, one-sided exclusions |
| data licensing + leakage | G12, G20 | licenses, rule-level held-out |
| rule quality | G25, G26, G27, G36, G37 | constraint hygiene, three axes, structural certification, bite |
| statistics & power | G30b, G31, G32 | CIs, concordance p-values, placebo correction |
| signal & reward design | G28, G28b, G29, G33, G38, G39, G40 | weight band, coverage vs direction, capability floor, teachability, pairwise validity |
| reproducibility | G34, G35 | stack replication, missed applicability |
| formal layer (p6) | G41, G42 | decidable defects, kernel certificates |
| still failing | **G21, G24** (predicate coverage 26/87), **G31** (concordance: 16/8 decisive pairs, null not rejected) | blockers kept visible, not hidden |

---

## 4. Route map: how a grammar gradient could exist

```
                        ┌─ corpus-average cue rules ──────► SATURATED / ANTI-PROFESSIONAL  (§13-16)
   want: a reward that  ├─ mine the policy's own errors ──► nothing teachable (0/155)        (§15)
   gives a policy a     ├─ structural rules + GRPO ───────► detector works, error absent    (§19-20)
   grammar gradient ────┼─ manufactured pairwise negatives ► no grammar-specific margin      (§22)
                        │
                        ├─ RAISE INSTRUMENT RECALL (A) ─► frame channel saturated ~70%  ← OPEN, capped
                        │                                 next: lemma/morphology (P3 argument, measured)
                        └─ DECIDABLE LAYER (B, p6) ─────► 3 unsatisfiable cards found in the
                                                          reward path, 23 conflicts          ← OPEN
                                                          blocker: \b in the formal fragment
```

---

## 5. Retractions (each one cost measurement, and each is now pinned by a test)

| # | Claim | What was wrong | Now enforced by |
|---|---|---|---|
| 1 | "0.39% of professional translations get a false penalty" | Goodhart: 2,041 of 3,981 checks belonged to a rule that cannot bite | G27 discrimination floor |
| 2 | "advantage coverage 0.0% on an unbiased prompt set" | `--rollouts 1` ⇒ spread 0 by construction | null-spread guard + test |
| 3 | "the reward ranks rollouts opposite to professionals" | 2-vs-8 split read as a direction; p=0.109 vs p=0.508 | G31 prints the p-value |
| 4 | "the structural card lifted coverage 5.0%→21.2%" | "certified" vs "not looked at" = tagger recall in grammar's clothes | one-sided enforcement + G36b |
| 5 | "the concordance shortlist is refuted" / "…is real" | 5–12 decisive pairs is noise either way | `groups_needed_for_decisive_floor` |

---

## 6. Reproduce

```bash
PY=/raid/yewei/.venvs/gm-lite/bin/python          # pipeline; gm-sft = torch/transformers/peft
cd /raid/yewei/projects_yewei/GramMetaRL
$PY -m pytest tests/ -q                                     # 60 passed
OMP_NUM_THREADS=4 $PY scripts/smoke_test.py --cards data/rules/mbg_cards_condv4.jsonl \
    --policy-endpoint http://127.0.0.1:11434/v1 --policy-model gemma3:12b          # gate table
$PY scripts/rule_teachability_table.py                      # §18 → artifacts/audit/
$PY scripts/make_structure_negatives.py --max-per-card 6000 # §19 → data/processed/grammar_pairs
$PY scripts/pairwise_placebo_control.py --model <gemma3-12b> \
    --adapters ",artifacts/sft/gemma3_12b_condv3_lora"      # §20 → G40
$PY scripts/poslite_lexicon_ab.py --eval-rows 8000 --out artifacts/audit/poslite_lexicon_ceiling.json
# formal branch
cd ../GramMetaRL_p6 && LEAN_BIN=/raid/yewei/tools/lean-4.15.0-linux/bin/lean \
  $PY scripts/lean_pilot.py --cards data/rules/mbg_cards_condv4.jsonl --out artifacts/lean_condv4
```

Not tracked (regenerable): rollout logs `artifacts/p1/rollouts_*.jsonl`, SFT/DPO adapter weights,
`data/processed/gated_condv3`, `data/processed/grammar_pairs`. Tracked: all card sets, CC0 labels,
audit and p1 JSON evidence.

## 7. Compute plan for the off-host GPUs (measured: `trux → watson` and `trux → spark` both have no route on :22)

| Job | Host | Why it is a GPU job | How to submit |
|---|---|---|---|
| Weak-policy error probe: do spontaneous V1 / neg-order errors appear at all when the policy is *worse*? | ~~watson~~ **done on trux** (Ollama, no route to watson) | sampling many rollouts from a small model | `scripts/trux_weak_policy_probe.sh` — answered: no (evidence §25) |
| SFT/DPO at 12B with more pairs than the LoRA smoke | watson / spark GB10 122 GiB | memory-bound | submit from the laptop (Slurm), repo via git |
| POS tagger feasibility (does a real UD tagger break the ~70% finite ceiling?) | trux CPU | CPU-only | **done** — `scripts/pos_tagger_ceiling.py`, spacy `de_core_news_sm` in `/raid/yewei/.venvs/gm-tag`: no gain, agreement falls (evidence §24) |
