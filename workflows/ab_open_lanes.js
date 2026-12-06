export const meta = {
  name: 'grammetarl_ab_open_lanes',
  description: 'POS-tagger ceiling experiment; word-boundary support in the p6 formal fragment plus Lean re-run; capability floor in the teachability table; independent review of three load-bearing claims',
  phases: [{ title: 'Experiments' }, { title: 'Review' }],
}

const ROOT = args.root
const P6 = args.p6
const PY = args.py
const LEAN = args.lean
const CARDS = args.cards

const RULES = 'Ground rules, non-negotiable: you are ONE lane of several running concurrently on one project. ' +
  'Touch ONLY the files listed as yours. Run NO git command of any kind; the parent commits everything. ' +
  'Machine is trux and the repo interpreter is ' + PY + '. Outbound internet works (pypi, github, huggingface). ' +
  'Report exact measured numbers plus the command output you relied on, and anything you could not do. ' +
  'No rounding, no optimism, no inferred results.'

phase('Experiments')

const p1 = runs.run('pos_tagger', {
  agent: 'worker',
  task: RULES +
    '\n\nRepo ' + ROOT + '. Question: grammetarl/poslite.py is a dependency-free tagger whose FINITE class finds a finite verb in only about 70 percent of target sentences, and both frame induction and morphological paradigm completion are saturated (see artifacts/audit/poslite_lexicon_ceiling.json). Does an INDEPENDENT POS tagger break that ceiling on Luxembourgish?' +
    '\nRead grammetarl/poslite.py and scripts/poslite_lexicon_ab.py before writing anything.' +
    '\n1. Create a SEPARATE venv /raid/yewei/.venvs/gm-tag with /raid/yewei/.local/bin/uv and UV_PYTHON_DOWNLOADS=auto, and install a UD tagger there (spacy plus de_core_web_sm, or stanza with ud_de, or UDPipe). Luxembourgish has no public model so German is the closest proxy; record exactly what you used and its version.' +
    '\n2. Write scripts/pos_tagger_ceiling.py. It reads data/external/pairs_en_lb.jsonl with fit = first 24000 rows and held-out = rows 24000 onward. On the SAME target sentences report targets_with_finite_poslite (is_finite or tag_tokens FINITE) and targets_with_finite_tagger under two readings: strict (UD VERB with a finite Mood or Tense feature) and any-VERB.' +
    '\n3. Substitution test: build the tagger finite TYPE set from the FIT half only, pass it to grammetarl.poslite.set_extra_verbs, then evaluate the structural constraints on the HELD-OUT half exactly the way the evaluate() function in scripts/poslite_lexicon_ab.py does (import that module; constraints S2_subord_verb_final, S3_neg_after_finite, S4_v1_only_if_question). Report n and agreement before and after.' +
    '\n4. Hand-audit 25 disagreement rows where poslite sees no finite verb but the tagger does: print the sentence, the tagger token with features, and whether the tagger is right for Luxembourgish. Count tagger_wrong.' +
    '\n5. Write artifacts/audit/pos_tagger_ceiling.json with tagger_name, tagger_model, both coverage readings, heldout_agreement_before and heldout_agreement_after, blind_rate_before and blind_rate_after, disagreement_audit with n, tagger_wrong and examples, a verdict field (broken or not_broken), and a note that the shipped lexicon was not modified.' +
    '\nNever edit grammetarl/poslite.py, grammetarl/validator.py or data/rules/poslite_verb_lexicon.json. Your files: scripts/pos_tagger_ceiling.py, artifacts/audit/pos_tagger_ceiling.json, and the venv /raid/yewei/.venvs/gm-tag.',
})

const p2 = runs.run('wordboundary', {
  agent: 'worker',
  task: RULES +
    '\n\nWork ONLY inside ' + P6 + ', a linked git worktree on branch p6-lean-verified-grammar. Never touch ' + ROOT + '.' +
    '\nContext: grammetarl/formal/regex_dfa.py compiles a deliberately small regex fragment into DFAs over a finite character alphabet with START and END sentinels. It rejects zero-width assertions, so all 16 source_conditional guards in ' + CARDS + ' return out_of_fragment and guard satisfiability stays undecided.' +
    '\n1. Read regex_dfa.py fully first.' +
    '\n2. Implement the word-boundary assertion soundly: a boundary holds between two adjacent symbols iff exactly one of them is a word character. Define the word-character set from the alphabet (letters including accented, digits; sentinels non-word) and justify it in a comment. Implement it in the automaton construction. Dropping the assertion or replacing it with a literal is forbidden: an unsound approximation makes an unsatisfiability verdict wrong, and that is the only thing this layer exists for.' +
    '\n3. Add tests/test_formal_wordboundary.py pinning at least: boundary-wrapped more accepts the bare word and the word inside a sentence but rejects it glued to other letters; boundary then x rejects ax; x then boundary rejects xa; a pattern consisting only of a boundary compiles and its emptiness verdict is stated; every source_pattern guard in ' + CARDS + ' compiles without UnsupportedRegex.' +
    '\n4. ' + PY + ' -m pytest tests/ -q must report at least 68 passed.' +
    '\n5. Re-run: LEAN_BIN=' + LEAN + ' ' + PY + ' scripts/lean_pilot.py --cards ' + CARDS + ' --max-chars 90 --max-claims 6 --out artifacts/lean_condv4 and paste the applicability= and lean_cases= lines verbatim.' +
    '\n6. Then run LEAN_BIN=' + LEAN + ' ' + PY + ' scripts/smoke_test.py --cards ' + CARDS + ' and paste the G41 and G42 detail lines and the PASS/FAIL/WARN tally verbatim.' +
    '\nReport: your word-character definition, guard verdict counts before versus after, the ids of any card proved never-applicable or provably unguarded, and the kernel result.',
})

const p3 = runs.run('capfloor', {
  agent: 'worker',
  task: RULES +
    '\n\nRepo ' + ROOT + '. Your files: scripts/rule_teachability_table.py, tests/test_p0_gates.py, and the regenerated artifacts/audit/rule_teachability_table.json. Touch nothing else.' +
    '\nTwo exclusions because a background process is writing right now: skip rollout logs named rollouts_gemma3_latest_breadth80.jsonl and rollouts_qwen2_5_3b_16k*_breadth80.jsonl, and skip any log whose final line is not newline-terminated.' +
    '\nMake the capability floor of each rollout corpus first-class. Per log, over its policy hypotheses, compute capability_floor_rate as the share containing at least 2 Luxembourgish closed-class markers taken from the closed classes in grammetarl/poslite.py (DET, POSS, ADP, CONJ_SUB, NEG members such as den, der, et, datt, net, mee, vum, zur). Drop any marker identical to a common French or English word and record the exact marker set in the artifact so the measure is auditable. Add capability_floor_rate and capability_limited (rate below 0.5) to every per_log entry. Do not change the verdict vocabulary, the strata logic, or the Fisher tests.' +
    '\nExtend tests/test_p0_gates.py so every per_log entry must carry capability_floor_rate in [0,1] and a boolean capability_limited, keeping the existing closed-vocabulary assertion.' +
    '\nThen run ' + PY + ' scripts/rule_teachability_table.py and then ' + PY + ' -m pytest tests/ -q. Report the printed table, the per-log capability floors, and the test count.',
})

const [tagger, boundary, capfloor] = await Promise.all([p1, p2, p3])

phase('Review')

const review = await runs.run('review', {
  agent: 'reviewer',
  task: 'Read-only attack on three load-bearing claims. Do not edit any file and run no git write command. Machine is trux; read-only shell is allowed.' +
    '\n\nRepo ' + ROOT + ', worktree ' + P6 + '.' +
    '\nClaim 1: scripts/pairwise_placebo_control.py with artifact artifacts/audit/pairwise_placebo_control.json concludes that a random word permutation is rejected harder than the grammatical error, so these preference pairs teach fluency and not grammar. That rests on comparing three log-probability margins over the same chosen sentence. Hunt for a confound that could fake it: do all three variants share an identical prompt prefix and the same number of scored completion tokens? is the placebo really a permutation of the same words (check index_map and the slot logic in grammetarl/poslite.py)? does the verifier flag rate come from the exact string that was scored, i.e. exactly one shuffle draw per pair? is the identity margin exactly zero by construction? does pair_accuracy agree with the sign of the margins?' +
    '\nClaim 2: in the p6 worktree, grammetarl/formal/card_analysis.py plus grammetarl/formal/admission.py and artifacts/lean_condv4/analysis.json report three cards as provably unsatisfiable AND reward-active, which makes gate G41 FAIL. Independently re-derive from the regexes in ' + CARDS + ' whether LB_8925c39346bf, LB_37643acfef1c and LB_b6ca111c6511 really have positives intersect not-exclusions empty. Then check admission.py: are those three really counted reward_active? Name any card that should be quarantined and is not, or the reverse.' +
    '\nClaim 3: scripts/rule_teachability_table.py with artifacts/audit/rule_teachability_table.json. Are the two prompt regimes really disjoint (cue-targeted logs chosen so a named rule can decide, versus card-independent breadth logs)? Is the Fisher test really computed over prompts rather than hypotheses? Can the closed verdict vocabulary hide a tiny n? Quote the exact lines.' +
    '\nFor each finding give file, line, severity critical or major or minor, why it matters, and the smallest fix. If a claim survives, state precisely what you checked.',
})

return {
  pos_tagger: tagger.output,
  wordboundary: boundary.output,
  capfloor: capfloor.output,
  review: review.output,
}
