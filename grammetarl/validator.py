from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass

from .llm_http import DEFAULT_MAX_TOKENS, chat_text
from .prompt_manager import render_prompt
from .schema import MBGCard, RuleConstraint


@dataclass(slots=True)
class RuleCheckResult:
    rule_id: str
    passed: bool
    messages: list[str]
    # True when a must_exclude pattern matched nothing at all, so the "pass" proves nothing.
    # Anchored excludes such as ^(?!zur).*der$ searched over a whole sentence always match zero
    # tokens, which inflated apparent rule firing (measured on 400 real en->lb pairs).
    vacuous: bool = False
    # Three-valued outcome. `not_applicable` and `unknown` must contribute NO reward term:
    # checking a rule that does not govern the sentence is a guaranteed false penalty.
    verdict: str = "unknown"  # satisfied | violated | not_applicable | unknown
    applicability: str = "unknown"  # applicable | not_applicable | unknown


@dataclass(slots=True)
class VerificationReport:
    sentence: str
    translation: str
    overall_passed: bool
    results: list[RuleCheckResult]
    decided: int = 0  # rules with an actual verdict (satisfied/violated)

    def verdicts(self) -> list[str]:
        return [r.verdict for r in self.results]

    def rule_ids(self) -> list[str]:
        """Aligned with verdicts(), so reliability weights can be attached to each check."""
        return [r.rule_id for r in self.results]


def has_source_conditional(card: MBGCard) -> bool:
    """True if any constraint derives applicability from the SOURCE side.

    Such a card needs no target-side applicability predicate: the source pattern already decides when
    the rule applies, and applicability precision there is measured rather than guessed.
    """
    return any(k.kind in ("source_conditional", "pos_conditional") and k.source_pattern
               for k in card.output_constraints)


class TranslationVerifier:
    def __init__(
        self,
        llm_endpoint: str | None = None,
        llm_model: str | None = None,
        api_key: str | None = None,
        normalize: bool = True,
        require_applicability: bool = True,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> None:
        self.llm_endpoint = llm_endpoint.rstrip("/") if llm_endpoint else None
        self.llm_model = llm_model
        self.api_key = api_key
        self.normalize = normalize
        self.max_tokens = max_tokens
        # Diagnostic callers (constraint-quality gates) set this False to evaluate output
        # constraints regardless of applicability. The RL path must keep True: a rule that does not
        # govern the sentence must not emit a penalty.
        self.require_applicability = require_applicability

    @staticmethod
    def normalize_text(text: str) -> str:
        """NFKC + casefold + whitespace collapse + strip sentence-final punctuation.

        Without this, clause-final constraints (a pattern ending in `$`) fail on a trailing
        period, and case-insensitive rules silently miss. Patterns are matched against this
        normalized form, so write them case-insensitively.
        """
        # Typographic-quote fold, BEFORE any pattern sees the text. The licensed CC0 corpus uses the
        # RIGHT SINGLE QUOTATION MARK (U+2019) exclusively - 4,420 occurrences, 0 ASCII apostrophes, and
        # 3,364 of 8,972 professional sentences contain one. Every constraint written with an ASCII
        # apostrophe therefore silently never matched, which covers the elision forms that Luxembourgish
        # uses constantly (d’, l’, n’, wéinst’m). This is a normalization defect, not a linguistic
        # finding: I nearly recorded "the proclitic form is absent from this corpus" while the corpus
        # contains `d’KI` and `d’Méiglechkeet` outright.
        #
        # NOTE the consequence, stated because it is the lesson of section 34 again: this changes what
        # the verifier decides, so any reliability weight, quality matrix or certification artifact
        # produced before this fold is a measurement of a verifier that no longer exists. The staleness
        # guard (G45) fails on them via validator_sha256 by design; regenerate, do not trust.
        out = unicodedata.normalize("NFKC", text).casefold()
        out = out.replace("\u2019", "'").replace("\u2018", "'")   # ’ ‘ -> '
        out = out.replace("\u201c", '"').replace("\u201d", '"')   # “ ” -> "
        out = re.sub(r"\s+", " ", out).strip()
        out = re.sub(r"[.,!?;:\"'’””]+$", "", out)
        return out

    def verify(self, sentence: str, translation: str, rules: list[MBGCard]) -> VerificationReport:
        src_norm = self.normalize_text(sentence) if self.normalize else sentence
        tgt_norm = self.normalize_text(translation) if self.normalize else translation
        results = [self._verify_single_rule(src_norm, tgt_norm, rule) for rule in rules]
        decided = [r for r in results if r.verdict in ("satisfied", "violated")]
        overall = all(r.verdict != "violated" for r in results)
        return VerificationReport(
            sentence=sentence,
            translation=translation,
            overall_passed=overall,
            results=results,
            decided=len(decided),
        )

    # --- applicability -----------------------------------------------------------
    def _applicability(self, rule: MBGCard, src_norm: str, tgt_norm: str) -> tuple[str, list[str]]:
        """Decide whether the rule is in play at all.

        Only self-test-admitted regex predicates count. Any-of semantics: the grammar books state
        triggers as alternative conditions ("when X" / "when Y"), so one satisfied predicate is
        enough to make the rule applicable. With no usable predicate the answer is `unknown`, and
        the reward layer must abstain rather than guess.
        """
        preds = [p for p in rule.applicability if p.accepted and p.kind == "regex" and p.pattern]
        if not self.require_applicability:
            return "applicable", ["applicability not required by caller"]

        # A source-conditional constraint carries its own applicability: the condition on the SOURCE
        # side. It takes precedence over a target-side predicate, because that is the axis that failed
        # measurement (compiled target-side predicates: micro precision 0.25), and because the rule
        # only claims anything when the source exhibits the phenomenon.
        conds = [c for c in rule.output_constraints
                 if c.kind in ("source_conditional", "pos_conditional") and c.source_pattern]
        if conds:
            cmsgs: list[str] = []
            for c in conds:
                n, how = self._pattern_hits(c.source_pattern, src_norm, "sentence")
                if n < 0:
                    cmsgs.append(f"source condition {c.source_pattern!r} => invalid regex")
                    continue
                cmsgs.append(f"source-derived applicability: {c.source_pattern!r} => {n} hit(s) [{how}]")
                if n > 0:
                    return "applicable", cmsgs
            return "not_applicable", cmsgs

        if not preds:
            return "unknown", ["no accepted applicability predicate"]
        msgs: list[str] = []
        for p in preds:
            text = tgt_norm if p.side == "target" else src_norm
            n, how = self._pattern_hits(p.pattern, text, p.level)
            if n < 0:
                msgs.append(f"trigger[{p.side}] {p.pattern!r} => invalid regex")
                continue
            holds = (n == 0) if p.negated else (n > 0)
            msgs.append(f"trigger[{p.side}] {p.pattern!r} => {n} hit(s) [{how}] negated={p.negated}")
            if holds:
                return "applicable", msgs
        return "not_applicable", msgs

    def _verify_single_rule(
        self,
        sentence: str,
        translation: str,
        rule: MBGCard,
    ) -> RuleCheckResult:
        messages: list[str] = []
        passed = True
        vacuums = 0

        applicability, app_msgs = self._applicability(rule, sentence, translation)
        messages.extend(app_msgs)
        if applicability == "not_applicable":
            # Do not evaluate the rule's constraints: it would be a guaranteed false penalty.
            return RuleCheckResult(
                rule_id=rule.id,
                passed=True,
                messages=messages,
                verdict="not_applicable",
                applicability="not_applicable",
            )

        # A verdict must come from a constraint that could actually decide something. Deferred kinds
        # (equivalence/optionality), vacuous patterns, and un-routed llm_check constraints all
        # contribute a message but no decision - otherwise a card with nothing executable would be
        # reported "satisfied", which is a silent false positive in the reward.
        decided = 0
        for cons in rule.output_constraints:
            haystack = self.normalize_text(translation) if self.normalize else translation
            ok, msg, vacuous = self._check_constraint(cons, haystack, sentence)
            messages.append(msg)
            if vacuous:
                vacuums += 1
                continue
            if cons.kind in ("equivalence", "optionality", "note"):
                continue
            if cons.kind == "llm_check" and not (self.llm_endpoint and self.llm_model):
                continue
            decided += 1
            if not ok:
                passed = False

        if self.llm_endpoint and self.llm_model:
            llm_constraints = [c for c in rule.output_constraints if c.kind == "llm_check"]
            for cons in llm_constraints:
                ok, msg = self._llm_check(sentence, translation, rule, cons)
                messages.append(msg)
                if not ok:
                    passed = False

        if not rule.output_constraints:
            messages.append("No machine-checkable constraints on this rule.")

        verdict = "unknown"
        if applicability == "applicable" and decided:
            verdict = "satisfied" if passed else "violated"

        return RuleCheckResult(
            rule_id=rule.id,
            passed=passed,
            messages=messages,
            vacuous=vacuums > 0,
            verdict=verdict,
            applicability=applicability,
        )

    # --- level-aware matching -------------------------------------------------------
    # A card constraint operates at some linguistic level. Extraction routinely produces
    # word-level anchored patterns (^word$) that cannot match a sentence, so the level must be
    # resolved before matching, otherwise every correct translation fails the rule.

    @staticmethod
    def _is_anchored(pattern: str) -> bool:
        return pattern.startswith("^") or pattern.endswith("$")

    # A pattern spans more than one word if it mentions spaces or unbounded interior spans.
    _PHRASAL_MARKERS = (" ", r"\s", ".*", ".+", "{2", r"\W")

    @classmethod
    def _is_phrasal(cls, pattern: str) -> bool:
        return any(m in pattern for m in cls._PHRASAL_MARKERS)

    @classmethod
    def _resolve_level(cls, c: RuleConstraint, pattern: str) -> str:
        """Explicit `level` wins; otherwise infer.

        \b(well|datt)\b.*\b(ass|gaangen)$ is sentence-level even though it is anchored,
        while ^(dat|hatt|et|seng)$ is a word-level form inventory.
        """
        if c.level:
            return c.level
        if cls._is_anchored(pattern) and not cls._is_phrasal(pattern):
            return "token"
        return "sentence"

    @staticmethod
    def _tokens(text: str) -> list[str]:
        return [t for t in re.split(r"\s+", text.strip()) if t]

    @classmethod
    def _pattern_hits(cls, pattern: str, text: str, level: str) -> tuple[int, str]:
        """Return (n_matches, how). Anchored patterns are matched token-wise."""
        try:
            if level == "token":
                n = 0
                for tok in cls._tokens(text):
                    bare = tok.strip("\"“”‘’()[]{}«»,.;:!?-")
                    for candidate in {tok, bare}:
                        if candidate and re.search(pattern, candidate):
                            n += 1
                            break
                return n, "token-wise"
            return len(re.findall(pattern, text)), "whole-string"
        except re.error as exc:
            return -1, f"invalid regex: {exc}"

    def _check_constraint(
        self, c: RuleConstraint, translation: str, source: str | None = None
    ) -> tuple[bool, str, bool]:
        if c.kind == "must_include_regex":
            if not c.value:
                # Nothing executable: same convention as source_conditional below and as the deferred
                # kinds, so an unusable constraint contributes no verdict rather than a negative one.
                return True, "must_include_regex declares no pattern => undecidable", True
            level = self._resolve_level(c, c.value)
            n, how = self._pattern_hits(c.value, translation, level)
            if n < 0:
                return False, f"must_include_regex({c.value}) => {how}", False
            if n == 0 and level == "token":
                # Anchored pattern also failed token-wise; report the level so the card can be fixed.
                return False, f"must_include_regex({c.value}) => False [{how}; anchored]", False
            return n > 0, f"must_include_regex({c.value}) => {n} hit(s) [{how}]", False

        if c.kind == "must_exclude_regex":
            if not c.value:
                # An exclusion with no pattern forbids nothing, so it cannot evidence a violation.
                return True, "must_exclude_regex declares no pattern => undecidable", True
            level = self._resolve_level(c, c.value)
            n_tok, _ = self._pattern_hits(c.value, translation, "token")
            n_str, how = self._pattern_hits(c.value, translation, "sentence")
            if n_tok < 0 or n_str < 0:
                return False, f"must_exclude_regex({c.value}) => invalid regex", False
            hits = max(n_tok, n_str)
            if hits == 0:
                # Nothing matched: the exclusion is untested, which is not evidence of correctness.
                return True, f"must_exclude_regex({c.value}) => 0 hits [{how}] VACUOUS", True
            return False, f"must_exclude_regex({c.value}) => {hits} violation(s)", False

        if c.kind == "source_conditional":
            if not c.source_pattern or not (c.value or c.values):
                return True, "source_conditional is missing its source or target pattern", True
            if source is None:
                return True, "source_conditional needs the source sentence", True
            n, how = self._pattern_hits(c.source_pattern, source, "sentence")
            if n < 0:
                return False, f"source_conditional source pattern {c.source_pattern!r} => {how}", False
            if n == 0:
                # The source does not exhibit the phenomenon: the rule does not govern this pair.
                return True, f"source pattern absent ({how}) => rule does not govern", True
            alts = [v for v in (c.values or []) if v] or ([c.value] if c.value else [])
            hits = 0
            for alt in alts:
                m, _ = self._pattern_hits(alt, translation, c.level or "phrase")
                if m < 0:
                    return False, f"source_conditional target pattern {alt!r} invalid", False
                hits += m
            if c.negate:
                if hits > 0:
                    return False, (
                        f"source exhibits X ({how}) and target shows the forbidden shape "
                        f"({alts}) => violated"
                    ), False
                return True, f"source exhibits X ({how}) and the forbidden shape is absent", False
            if hits == 0:
                return False, (
                    f"source exhibits X ({how}) but target lacks Y ({alts}) => violated"
                ), False
            return True, f"source exhibits X ({how}) and target realizes Y ({hits} hit(s))", False

        if c.kind == "pos_conditional":
            alts = [x for x in (c.values or []) if x] or ([c.value] if c.value else [])
            if not alts:
                return True, "pos_conditional has no pattern over the POS serialisation", True
            if c.source_pattern:
                if source is None:
                    return True, "pos_conditional needs the source sentence", True
                n, how = self._pattern_hits(c.source_pattern, source, "sentence")
                if n < 0:
                    return False, f"pos_conditional source pattern {c.source_pattern!r} => {how}", False
                if n == 0:
                    return True, f"source condition absent ({how}) => rule does not govern", True
            from .poslite import serialize

            ser = serialize(translation)
            if not ser:
                return True, "POS serialisation empty => cannot decide", True
            if c.requires_tags:
                missing = [t for t in c.requires_tags if f"/{t}" not in ser]
                if missing:
                    return True, (f"POS-lite sees no {'/'.join(missing)} in this target "
                                  f"=> instrument blind, rule does not govern"), True
            hits = 0
            for alt in alts:
                m, _ = self._pattern_hits(alt, ser, "any")
                if m < 0:
                    return False, f"pos_conditional pattern {alt!r} invalid", False
                hits += m
            if c.negate:
                if hits > 0:
                    return False, (
                        f"POS serialisation shows the forbidden order ({hits} hit(s) of {alts}) "
                        f"=> violated"
                    ), False
                # ONE-SIDED EVIDENCE. An exclusion whose forbidden shape is absent proves nothing:
                # it may be absent because the order is right, or because POS-lite never saw the
                # finite verb to begin with. Marking it vacuous keeps the verdict at `unknown` so
                # the rule cannot earn reward for an absence. (Measured: when this was decisive, a
                # card that violated 0 policies and 0 references raised advantage coverage from
                # 5.0% to 21.2% purely by distinguishing "certified" from "not looked at".)
                return True, ("POS serialisation does not show the forbidden order "
                              "(one-sided: absence of the bad order certifies nothing)"), True
            if hits == 0:
                return False, (
                    f"source condition holds but the required order is absent ({alts}) => violated"
                ), False
            return True, f"required word order present ({hits} hit(s))", False

        if c.kind == "must_include_any_regex":
            alts = [v for v in (c.values or []) if v]
            if not alts and c.value:
                alts = [c.value]
            if not alts:
                return True, "must_include_any_regex has no alternatives => undecidable", True
            level = c.level or self._resolve_level(c, alts[0])
            hits = []
            for alt in alts:
                n, how = self._pattern_hits(alt, translation, level)
                if n < 0:
                    return False, f"must_include_any_regex({alt!r}) => {how}", False
                hits.append(n)
            total = sum(hits)
            if total == 0:
                return False, f"must_include_any_regex({alts}) => 0 hits", False
            return True, f"must_include_any_regex({alts}) => {total} hit(s)", False

        if c.kind in ("equivalence", "optionality"):
            # Not decidable without a morphology engine: record it, but emit no verdict downstream.
            return True, f"DEFERRED {c.kind}: needs a morphology engine (P3)", True

        if c.kind == "token_count_range":
            toks = translation.split()
            min_t = c.min_tokens if c.min_tokens is not None else 0
            max_t = c.max_tokens if c.max_tokens is not None else 10**9
            ok = min_t <= len(toks) <= max_t
            return ok, f"token_count_range({min_t}, {max_t}) => {len(toks)}", False

        if c.kind in {"llm_check", "note"}:
            return True, f"Deferred check: {c.description}", True

        return False, f"Unknown constraint kind: {c.kind}", False

    def _llm_check(
        self,
        sentence: str,
        translation: str,
        rule: MBGCard,
        constraint: RuleConstraint,
    ) -> tuple[bool, str]:
        prompt = render_prompt(
            "validator_user.j2",
            sentence=sentence,
            translation=translation,
            rule_id=rule.id,
            rule_scope=rule.scope,
            constraint_description=constraint.description,
        )
        system_prompt = render_prompt("validator_system.j2")
        content, _usage = chat_text(
            endpoint=self.llm_endpoint,
            model=self.llm_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            api_key=self.api_key,
            timeout=120,
            max_tokens=self.max_tokens,
            temperature=0.0,
        )

        match = re.search(r"\{.*\}", content, flags=re.DOTALL)
        if not match:
            return False, f"LLM verifier invalid output: {content[:120]}"
        parsed = json.loads(match.group(0))
        ok = bool(parsed.get("passed", False))
        reason = str(parsed.get("reason", ""))
        return ok, f"llm_check => {ok}. {reason}"
