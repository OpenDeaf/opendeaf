"""Phi-4 / Kaushik-CAD Style Counterfactual Minimal-Pair Generator for HK Cantonese & HKSL.

Targets Mid-Training annealing and Post-Training SFT / PTS-DPO / RLVR (GSPO / Dr. GRPO / HARPO),
systematically curing high-stakes negation, scope, voice, and numeral shortcuts:
  (a) False-negation lexical idioms (不斷進步, 無問題, 唔該晒, 不妨, 不知不覺, 無可厚非, 不約而同, 不計其數)
      paired against real negation / not-yet / prohibition minimal pairs
  (b) Double negation (唔係唔食藥, 並非不符合資格, 不得不…) resolving to affirmative / obligated
  (c) Unless / concessive conditionals (除非…否則…, 即使…仍須…)
  (d) A-not-A & polar questions (…唔…？, 有冇…？, …咗…未呀？) contrasted with declarative
      "仲未。" (NOT_YET) and "冇…" (NEGATED)
  (e) Reversible HKSL active vs Cantonese passive (被 / 畀: 病人畀醫生轉介 vs 醫生轉介病人)
      and HKSL numeral / HKD / currency / date minimal pairs
      (56/65, 12/21, HK$12,500 vs HK$250,000, US$50 vs HK$50, 兩萬五 vs 兩萬零五)
  (f) Built-in deterministic HARPO verifier + strict zero-overlap guard against frozen eval sets
      (status-26, app-24, spoken-20-held, transfer-18-extra) + od26 forbidden verbs/objects
  (g) Emits SFT/QA rows (compatible with od7_lora.py), PTS DPO chosen/rejected pairs,
      and RLVR prompt + verifier-oracle JSONL.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from decimal import Decimal, InvalidOperation
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence
import unicodedata


DEFAULT_EVAL_ROOT = Path(
    os.environ.get(
        "OPENDEAF_EVAL_ROOT",
        "./artifacts/eval",
    )
)

STATUS_TAGS: tuple[str, ...] = (
    "ASSERTED",
    "NEGATED",
    "NOT_YET",
    "PROHIBITED",
    "UNSPECIFIED",
    "NOT_REQUIRED",
)
STATUS_INDEX: dict[str, int] = {tag: idx for idx, tag in enumerate(STATUS_TAGS)}
LETTERS: str = "ABCDEF"
ROTATIONS: tuple[tuple[int, ...], ...] = tuple(
    tuple((i + r) % 6 for i in range(6)) for r in range(6)
)

# Exact 20 od26 forbidden verbs & objects (never used as target verbs or utterance substrings)
OD26_FORBIDDEN_VERBS: tuple[str, ...] = (
    "洗", "買", "收", "執", "煮", "寄", "開", "鎖", "搬", "還",
    "覆", "簽", "預訂", "刪除", "取消", "通知", "接", "叫", "拎", "交",
)
OD26_FORBIDDEN_OBJECTS: tuple[str, ...] = (
    "啲碗", "餸", "衫", "書包", "飯", "份文件", "冷氣", "門", "個紙箱", "本書",
    "嗰個訊息", "張回條", "間房", "張相", "個預約", "阿姨", "個細路", "外賣", "鎖匙", "份功課",
)

# Exact od26 generator tables for deterministic offline status-26 reconstruction
_OD26_ACTIONS: tuple[tuple[str, str], ...] = tuple(
    zip(OD26_FORBIDDEN_VERBS, OD26_FORBIDDEN_OBJECTS, strict=True)
)
_OD26_ACTORS: tuple[str, ...] = (
    "阿俊", "阿欣", "家姐", "表哥", "阿媽", "阿爸", "細佬", "你", "阿朗", "阿妹"
)
_OD26_DISTRACTORS: tuple[str, ...] = (
    "我已經返到屋企", "我冇去街市", "我仲未得閒",
    "今次唔准遲到", "你喺唔喺度呀", "今日唔使返工",
)

# Verbatim eval prompt / option strings from od26_run & compact_planner (never copied)
FORBIDDEN_EVAL_STRINGS: tuple[str, ...] = (
    "只係話冇做，冇講「未」。",
    "原句點樣講指定動作",
    "What does the sentence convey about the marked action? Choose the most specific meaning.",
    "It happened or is stated as true.",
    "It did not happen.",
    "It has not happened yet.",
    "It is forbidden.",
    "It is a question, with the outcome unspecified.",
    "It is not necessary.",
)

_UNSAFE_TOKENS: tuple[str, ...] = (
    "<|", "<think", "</think", "<s>", "</s>", "<unk>", "\0"
)

# Clean-room fresh QA prompt headers & options (distinct from od26_run / compact_planner)
_YUE_STATUS_HEADERS: tuple[str, ...] = (
    "細心閱讀下面嘅粵語句子，判斷指定動作嘅真實語義狀態。只回覆單一大楷英文字母（A至F）。",
    "分析句中對指定動作嘅實際語氣同真值（留意假否定成語、雙重否定、條件句同「仲未／冇」之別），揀一個英文字母 A-F。",
)
_EN_STATUS_HEADERS: tuple[str, ...] = (
    "Identify the true semantic status of the specified action, accounting for false-negation idioms, double negation, and conditionals. Reply with one letter A-F only.",
    "Select the exact polarity/modality label for the target action in the text below. Output a single uppercase letter (A-F).",
)

_YUE_STATUS_OPTIONS: tuple[tuple[str, ...], ...] = (
    (
        "正面成立：確實發生、持續成立或必須執行。",
        "純粹否定：明確表示冇發生，唔含「之後先做」意思。",
        "未然狀態：截至講話呢一刻仲未完成，仍然等緊發生。",
        "明令禁止：唔准、切勿或者阻止進行呢個動作。",
        "疑問或未定：發問、假設條件或結果尚未確立。",
        "無須執行：冇義務或唔需要進行呢個動作。",
    ),
    (
        "肯定成立或正面積極成立（包括假否定成語與雙重否定）。",
        "直接否認有發生過，屬單純否定。",
        "暫時仍未做到，到而家仲未完成。",
        "禁止或勸阻對方去做呢件事。",
        "提問、未確定或者取決於未實現條件。",
        "唔需要做，並無規定一定要做。",
    ),
)
_EN_STATUS_OPTIONS: tuple[tuple[str, ...], ...] = (
    (
        "Affirmed / holds true (including positive idioms and double negation).",
        "Negated outright (did not occur, distinct from still-pending).",
        "Not yet completed as of now (still pending).",
        "Prohibited / disallowed from taking place.",
        "Questioned, conditional, or undetermined outcome.",
        "Not required / no obligation to perform.",
    ),
    (
        "Stated affirmatively or confirmed as holding.",
        "Simply denied as not having occurred.",
        "Still pending / has not happened yet.",
        "Forbidden or warned against.",
        "Open question or unestablished condition.",
        "Optional / unnecessary to carry out.",
    ),
)


def plain_normalize(text: str) -> str:
    """NFKC casefold alphanumeric normalizer matching od7_core.plain()."""
    return "".join(
        ch for ch in unicodedata.normalize("NFKC", text or "").casefold() if ch.isalnum()
    )


def is_od7_safe(text: str) -> bool:
    """Match od7_core.safe(): non-empty string with no control/template special tokens."""
    return (
        isinstance(text, str)
        and bool(text.strip())
        and not any(tok in text for tok in _UNSAFE_TOKENS)
    )


def _reconstruct_status26_fingerprints() -> set[str]:
    """Deterministically reconstruct all 360 status-26 utterances offline."""
    fps: set[str] = set()
    for i, (v, obj) in enumerate(_OD26_ACTIONS):
        a, b, c = (_OD26_ACTORS[(i + j) % len(_OD26_ACTORS)] for j in (0, 3, 6))
        tail = v + obj
        lead = _OD26_DISTRACTORS[i % 6] + "。"
        sets = (
            (
                a + "已經" + v + "咗" + obj + "。",
                a + "冇" + tail + "。",
                a + "仲未" + tail + "。",
                a + "唔准" + tail + "。",
                a + "有冇" + tail + "呀？",
                a + "唔使" + tail + "。",
            ),
            (
                b + "有" + tail + "㗎",
                b + "根本冇" + tail,
                b + "都仲未" + tail + "喎",
                "唔准" + b + tail,
                b + v + "咗" + obj + "未呀",
                b + "唔需要" + tail,
            ),
            tuple(
                lead + s
                for s in (
                    c + v + "咗" + obj + "㗎喇。",
                    c + "當時無" + tail + "喎。",
                    c + "到而家都未" + tail + "喎。",
                    "記住，" + c + "唔可以" + tail + "。",
                    c + "係咪" + v + "咗" + obj + "呀？",
                    c + "今次唔駛" + tail + "㗎。",
                )
            ),
        )
        for group in sets:
            for sent in group:
                fps.add(plain_normalize(sent))
    return fps


# ---------------------------------------------------------------------------
# Strict Zero-Overlap & Forbidden-Lexicon Guard
# ---------------------------------------------------------------------------
class ContaminationError(ValueError):
    """Raised when generated training rows overlap frozen eval sets or forbidden od26 lexicons."""


@dataclass(frozen=True)
class OverlapAuditReport:
    """Audit certificate proving zero leakage across frozen eval sets and od26 lexicons."""

    checked_rows: int
    eval_sets_loaded: tuple[str, ...]
    eval_fingerprint_counts: dict[str, int]
    overlap_counts: dict[str, int]
    forbidden_verb_hits: tuple[dict[str, str], ...]
    forbidden_object_hits: tuple[dict[str, str], ...]
    forbidden_prompt_string_hits: tuple[dict[str, str], ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ZeroOverlapGuard:
    """Enforces 0 overlap against status-26, app-24, spoken-20-held, transfer-18-extra & od26 lexicons."""

    def __init__(
        self,
        *,
        eval_root: str | Path | None = None,
        extra_eval_sets: Mapping[str, Iterable[str]] | None = None,
    ) -> None:
        self.eval_root = Path(eval_root) if eval_root is not None else DEFAULT_EVAL_ROOT
        self.by_eval: dict[str, set[str]] = {}
        self._load_eval_sets(extra_eval_sets)

    def _load_eval_sets(self, extra_eval_sets: Mapping[str, Iterable[str]] | None) -> None:
        # 1. status-26: ALWAYS reconstruct offline AND merge JSON if mounted on disk
        s26 = _reconstruct_status26_fingerprints()
        p26 = self.eval_root / "status-26/eval/items.json"
        if p26.exists():
            raw = json.loads(p26.read_text(encoding="utf-8"))
            s26.update(plain_normalize(r["text"]) for r in raw.get("items", []))
        self.by_eval["status-26"] = s26

        # 2. app-24 compare.json
        s24: set[str] = set()
        p24 = self.eval_root / "app-24/eval/compare.json"
        if p24.exists():
            raw = json.loads(p24.read_text(encoding="utf-8"))
            for panel_rows in raw.get("panels", {}).values():
                for r in panel_rows:
                    s24.add(plain_normalize(r["text"]))
        self.by_eval["app-24"] = s24

        # 3. spoken-20-held
        s20: set[str] = set()
        p20 = self.eval_root / "spoken-20/eval/held.json"
        if p20.exists():
            raw = json.loads(p20.read_text(encoding="utf-8"))
            rows = raw if isinstance(raw, list) else raw.get("rows", raw.get("items", []))
            for r in rows:
                txt = (r.get("text") or r.get("prompt") or "").split("原話：")[-1]
                if txt:
                    s20.add(plain_normalize(txt))
        self.by_eval["spoken-20-held"] = s20

        # 4. transfer-18-extra
        s18: set[str] = set()
        p18 = self.eval_root / "transfer-18/eval/extra.json"
        if p18.exists():
            raw = json.loads(p18.read_text(encoding="utf-8"))
            rows = raw if isinstance(raw, list) else raw.get("rows", raw.get("items", []))
            for r in rows:
                txt = (r.get("text") or r.get("prompt") or "").split("原話：")[-1]
                if txt:
                    s18.add(plain_normalize(txt))
        self.by_eval["transfer-18-extra"] = s18

        if extra_eval_sets:
            for name, texts in extra_eval_sets.items():
                bucket = self.by_eval.setdefault(name, set())
                for t in texts:
                    bucket.add(plain_normalize(t))

    @staticmethod
    def extract_utterance_from_prompt(prompt: str) -> str:
        for line in prompt.splitlines():
            if line.startswith('{"text":'):
                try:
                    return str(json.loads(line)["text"])
                except (json.JSONDecodeError, KeyError):
                    pass
            if line.startswith("原句："):
                return line[3:]
            if line.startswith("句子："):
                return line[3:]
            if line.startswith("Sentence: "):
                return line[10:]
            if line.startswith("Utterance: "):
                return line[11:]
        if "\n原話：" in prompt:
            return prompt.split("\n原話：", 1)[1]
        return prompt

    def audit_rows(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        raise_on_violation: bool = True,
    ) -> OverlapAuditReport:
        overlap_counts: dict[str, int] = {k: 0 for k in self.by_eval}
        verb_hits: list[dict[str, str]] = []
        obj_hits: list[dict[str, str]] = []
        str_hits: list[dict[str, str]] = []

        for r in rows:
            rid = str(r.get("id", ""))
            prompt = str(r.get("prompt", ""))
            utt = str(r.get("utterance") or self.extract_utterance_from_prompt(prompt))
            target_action = str(r.get("target_action") or "")
            fp = plain_normalize(utt)

            for ev_name, fps in self.by_eval.items():
                if fp and fp in fps:
                    overlap_counts[ev_name] += 1

            # Check forbidden od26 objects as substrings in utterance
            for obj in OD26_FORBIDDEN_OBJECTS:
                if obj in utt:
                    obj_hits.append({"id": rid, "object": obj, "utterance": utt})

            # Check forbidden od26 verbs against target action & prompt action slots
            for v in OD26_FORBIDDEN_VERBS:
                if (
                    target_action == v
                    or f"目標動作：【{v}】" in prompt
                    or f"目標動作：{v}\n" in prompt
                    or f"Target action: [{v}]" in prompt
                    or f'"action": "{v}"' in prompt
                ):
                    verb_hits.append({"id": rid, "verb": v, "utterance": utt})

            # Check verbatim eval prompt strings
            for bad_s in FORBIDDEN_EVAL_STRINGS:
                if bad_s in prompt:
                    str_hits.append({"id": rid, "string": bad_s})

        passed = (
            all(v == 0 for v in overlap_counts.values())
            and not verb_hits
            and not obj_hits
            and not str_hits
        )

        report = OverlapAuditReport(
            checked_rows=len(rows),
            eval_sets_loaded=tuple(sorted(self.by_eval.keys())),
            eval_fingerprint_counts={k: len(v) for k, v in sorted(self.by_eval.items())},
            overlap_counts=overlap_counts,
            forbidden_verb_hits=tuple(verb_hits),
            forbidden_object_hits=tuple(obj_hits),
            forbidden_prompt_string_hits=tuple(str_hits),
            passed=passed,
        )

        if not passed and raise_on_violation:
            raise ContaminationError(
                f"Contamination detected: overlap={overlap_counts}, "
                f"forbidden_verbs={verb_hits[:3]}, forbidden_objects={obj_hits[:3]}, "
                f"forbidden_prompt_strings={str_hits[:3]}"
            )
        return report


# ---------------------------------------------------------------------------
# Deterministic HARPO Verifier Oracle (Status, Roles, Exact Rational Numerals)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class VerifierOracle:
    """Deterministic RLVR oracle specification supporting HARPO hard-gate penalties."""

    task_type: str  # "status_qa" | "role_qa" | "numeral_qa"
    expected_letter: str
    expected_label: str
    expected_status: str | None = None
    expected_agent: str | None = None
    expected_patient: str | None = None
    expected_voice: str | None = None
    expected_numeric: str | None = None
    expected_currency: str | None = None
    hard_fail_letters: tuple[str, ...] = ()
    harpo_hard_penalty: float = -1.5

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class VerificationResult:
    """HARPO-gated deterministic verification result."""

    passed: bool
    reward: float
    hard_gate_triggered: bool
    failure_reason: str | None
    normalized_prediction: str


_NUMERIC_VALUE_RE = re.compile(r"([+-]?\d[\d,]*(?:\.\d+)?)")
_CURRENCY_RE = re.compile(r"\b(HKD|USD|EUR|CNY|GBP|JPY)\b|HK\$|US\$|€|¥", re.IGNORECASE)


def _normalize_currency_token(raw: str) -> str | None:
    m = _CURRENCY_RE.search(raw or "")
    if not m:
        return None
    tok = m.group(0).upper()
    mapping = {"HK$": "HKD", "US$": "USD", "€": "EUR", "¥": "CNY"}
    return mapping.get(tok, tok)


def _parse_decimal(raw: str) -> Decimal | None:
    m = _NUMERIC_VALUE_RE.search(raw or "")
    if not m:
        return None
    try:
        return Decimal(m.group(1).replace(",", ""))
    except InvalidOperation:
        return None


def verify_prediction(oracle: VerifierOracle, prediction: str) -> VerificationResult:
    """Deterministically score a model prediction with HARPO hard-gate (-1.5 on critical errors)."""
    raw = (prediction or "").strip()
    if not raw:
        return VerificationResult(
            passed=False,
            reward=oracle.harpo_hard_penalty,
            hard_gate_triggered=True,
            failure_reason="empty_output",
            normalized_prediction="",
        )

    # 1. Single-letter multiple-choice verification (A-F)
    first_upper = raw.upper()
    if len(first_upper) == 1 and first_upper in LETTERS:
        if first_upper == oracle.expected_letter:
            return VerificationResult(
                passed=True,
                reward=1.0,
                hard_gate_triggered=False,
                failure_reason=None,
                normalized_prediction=first_upper,
            )
        hard_fail = first_upper in oracle.hard_fail_letters or oracle.task_type in (
            "role_qa",
            "numeral_qa",
        )
        return VerificationResult(
            passed=False,
            reward=oracle.harpo_hard_penalty if hard_fail else 0.0,
            hard_gate_triggered=hard_fail,
            failure_reason=(
                "harpo_hard_gate_polarity_or_slot_flip" if hard_fail else "wrong_option"
            ),
            normalized_prediction=first_upper,
        )

    # 2. Direct canonical status tag verification (e.g. RLVR free-form status output)
    if oracle.task_type == "status_qa" and oracle.expected_status:
        norm_tag = first_upper.replace(" ", "_")
        if norm_tag == oracle.expected_status:
            return VerificationResult(
                passed=True,
                reward=1.0,
                hard_gate_triggered=False,
                failure_reason=None,
                normalized_prediction=norm_tag,
            )
        # HARPO hard-gate: false_assertion or NEGATED<->NOT_YET collapse
        is_false_assertion = (
            norm_tag == "ASSERTED"
            and oracle.expected_status in {"NEGATED", "NOT_YET", "PROHIBITED"}
        )
        is_neg_notyet_collapse = {norm_tag, oracle.expected_status} == {"NEGATED", "NOT_YET"}
        is_false_neg_idiom_flip = (
            oracle.expected_status == "ASSERTED" and norm_tag in {"NEGATED", "PROHIBITED"}
        )
        hard_fail = is_false_assertion or is_neg_notyet_collapse or is_false_neg_idiom_flip
        return VerificationResult(
            passed=False,
            reward=oracle.harpo_hard_penalty if hard_fail else 0.0,
            hard_gate_triggered=hard_fail,
            failure_reason=(
                "false_assertion"
                if is_false_assertion
                else ("negated_not_yet_confusion" if is_neg_notyet_collapse else "status_mismatch")
            ),
            normalized_prediction=norm_tag,
        )

    # 3. Direct structured role verification (e.g. "AGENT=醫生|PATIENT=病人")
    if oracle.task_type == "role_qa" and oracle.expected_agent and oracle.expected_patient:
        if raw == oracle.expected_label or (
            f"AGENT={oracle.expected_agent}" in raw
            and f"PATIENT={oracle.expected_patient}" in raw
        ):
            return VerificationResult(
                passed=True,
                reward=1.0,
                hard_gate_triggered=False,
                failure_reason=None,
                normalized_prediction=raw,
            )
        return VerificationResult(
            passed=False,
            reward=oracle.harpo_hard_penalty,
            hard_gate_triggered=True,
            failure_reason="role_inversion_or_mismatch",
            normalized_prediction=raw,
        )

    # 4. Direct exact numeric / currency / date verification (THM-NUM-2 exact decimal equality)
    if oracle.task_type == "numeral_qa" and oracle.expected_numeric is not None:
        if raw == oracle.expected_label:
            return VerificationResult(
                passed=True,
                reward=1.0,
                hard_gate_triggered=False,
                failure_reason=None,
                normalized_prediction=raw,
            )
        exp_dec = _parse_decimal(oracle.expected_numeric)
        got_dec = _parse_decimal(raw)
        exp_cur = oracle.expected_currency
        got_cur = _normalize_currency_token(raw)
        if exp_dec is not None and got_dec is not None:
            cur_ok = (exp_cur is None) or (got_cur == exp_cur)
            if cur_ok and exp_dec == got_dec:
                return VerificationResult(
                    passed=True,
                    reward=1.0,
                    hard_gate_triggered=False,
                    failure_reason=None,
                    normalized_prediction=f"{got_cur + ' ' if got_cur else ''}{got_dec}",
                )
        return VerificationResult(
            passed=False,
            reward=oracle.harpo_hard_penalty,
            hard_gate_triggered=True,
            failure_reason="numeral_or_currency_mismatch",
            normalized_prediction=raw,
        )

    return VerificationResult(
        passed=False,
        reward=oracle.harpo_hard_penalty,
        hard_gate_triggered=True,
        failure_reason="invalid_format",
        normalized_prediction=raw,
    )


# ---------------------------------------------------------------------------
# Internal Rich Example & Format Emitters (SFT/QA, PTS DPO, RLVR)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CounterfactualItem:
    """Unified internal counterfactual example emitted into SFT, PTS-DPO, and RLVR formats."""

    id: str
    family: str
    trap_type: str
    minimal_pair_id: str
    flip_dimension: str
    utterance: str
    target_action: str
    prompt: str
    answer: str  # Single uppercase letter A-F (od7_lora.py compatible)
    rejected_answer: str
    contrast_reason: str
    oracle: VerifierOracle

    def to_sft_row(self) -> dict[str, str]:
        """Exact 4-key schema required by eval/probes/odq/od7_lora.py & od7_fit.py."""
        return {
            "id": self.id,
            "family": self.family,
            "prompt": self.prompt,
            "answer": self.answer,
        }

    def to_dpo_row(self) -> dict[str, Any]:
        """PTS DPO chosen/rejected preference pair."""
        return {
            "id": self.id,
            "family": self.family,
            "trap_type": self.trap_type,
            "minimal_pair_id": self.minimal_pair_id,
            "flip_dimension": self.flip_dimension,
            "prompt": self.prompt,
            "chosen": self.answer,
            "rejected": self.rejected_answer,
            "contrast_reason": self.contrast_reason,
            "utterance": self.utterance,
        }

    def to_rlvr_row(self) -> dict[str, Any]:
        """RLVR (GSPO / Dr. GRPO / HARPO) prompt + deterministic verifier oracle record."""
        return {
            "id": self.id,
            "family": self.family,
            "trap_type": self.trap_type,
            "minimal_pair_id": self.minimal_pair_id,
            "prompt": self.prompt,
            "oracle": self.oracle.to_dict(),
            "metadata": {
                "utterance": self.utterance,
                "target_action": self.target_action,
                "flip_dimension": self.flip_dimension,
                "contrast_reason": self.contrast_reason,
            },
        }


def _format_six_way_status_qa(
    utterance: str,
    target_action: str,
    gold_status_idx: int,
    rejected_status_idx: int,
    target_letter_pos: int,
    style_mode: int,
) -> tuple[str, str, str, tuple[str, ...]]:
    """Format a 6-way status QA prompt placing gold_status_idx at exact target_letter_pos (0..5)."""
    # Choose cyclic rotation so perm[target_letter_pos] == gold_status_idx
    shift = (gold_status_idx - target_letter_pos) % 6
    perm = tuple((pos + shift) % 6 for pos in range(6))
    assert perm[target_letter_pos] == gold_status_idx

    gold_letter = LETTERS[target_letter_pos]
    rejected_pos = perm.index(rejected_status_idx)
    rejected_letter = LETTERS[rejected_pos]

    # Identify HARPO hard-fail letters (false_assertion, NEGATED<->NOT_YET collapse, idiom flip)
    gold_tag = STATUS_TAGS[gold_status_idx]
    hard_fail_tags: set[str] = set()
    if gold_tag == "ASSERTED":
        hard_fail_tags.update({"NEGATED", "PROHIBITED"})
    elif gold_tag == "NEGATED":
        hard_fail_tags.update({"ASSERTED", "NOT_YET"})
    elif gold_tag == "NOT_YET":
        hard_fail_tags.update({"ASSERTED", "NEGATED"})
    elif gold_tag == "PROHIBITED":
        hard_fail_tags.update({"ASSERTED", "NOT_REQUIRED"})
    elif gold_tag == "UNSPECIFIED":
        hard_fail_tags.update({"ASSERTED", "NEGATED"})
    elif gold_tag == "NOT_REQUIRED":
        hard_fail_tags.update({"PROHIBITED", "ASSERTED"})
    hard_fail_letters = tuple(
        LETTERS[pos] for pos, cls_idx in enumerate(perm) if STATUS_TAGS[cls_idx] in hard_fail_tags
    )

    mode = style_mode % 4
    if mode in (0, 1):
        hdr = _YUE_STATUS_HEADERS[mode]
        opts = _YUE_STATUS_OPTIONS[mode]
        lines = [hdr, f"原句：{utterance}", f"目標動作：【{target_action}】"]
    elif mode == 2:
        hdr = _EN_STATUS_HEADERS[0]
        opts = _EN_STATUS_OPTIONS[0]
        lines = [hdr, f"Utterance: {utterance}", f"Target action: [{target_action}]"]
    else:
        hdr = _EN_STATUS_HEADERS[1]
        opts = _EN_STATUS_OPTIONS[1]
        payload = json.dumps({"text": utterance, "action": target_action}, ensure_ascii=False)
        lines = [hdr, payload]

    for pos, cls_idx in enumerate(perm):
        lines.append(f"{LETTERS[pos]}. {opts[cls_idx]}")

    return "\n".join(lines), gold_letter, rejected_letter, hard_fail_letters


# ---------------------------------------------------------------------------
# Trap Family (a): False-Negation Lexical Idioms vs Real Negation / Prohibition (144 rows)
# ---------------------------------------------------------------------------
_FALSE_NEGATION_SCENARIOS: tuple[dict[str, Any], ...] = (
    {
        "idiom": "不斷進步",
        "verb": "進步",
        "contexts": (
            ("阿明嘅手語表達", "佢哋團隊嘅字幕品質", "呢間診所嘅跟進服務"),
        ),
        "templates": (
            "{s}不斷進步，大家睇得清清楚楚。",
            "{s}今年根本冇進步，原地踏步。",
            "{s}截至而家仲未進步，仍須努力。",
            "{s}唔准隨便停落嚟，唔好放棄進步。",
            "{s}近排到底有冇進步呀？",
            "{s}已經達標，唔使再急住進步。",
        ),
        "neg_trap_reason": "False-negation idiom '不斷進步' means continuous progress (ASSERTED), not negation.",
    },
    {
        "idiom": "無問題",
        "verb": "通過",
        "contexts": (
            ("呢份資助申請", "今日嘅手語直播安排", "長者醫療券核對程序"),
        ),
        "templates": (
            "{s}完全無問題，已經順利通過。",
            "{s}出現重大遺漏，所以並冇通過。",
            "{s}審核仲進行緊，暫時仲未通過。",
            "{s}資料未核實前，唔准批准通過。",
            "{s}究竟有冇順利通過呀？",
            "{s}屬豁免類別，完全唔使額外通過。",
        ),
        "neg_trap_reason": "False-negation idiom '無問題' confirms approval (ASSERTED), never NEGATED.",
    },
    {
        "idiom": "唔該晒",
        "verb": "幫手",
        "contexts": (
            ("陳姑娘今日主動", "義工隊頭先即刻", "表妹專登過嚟"),
        ),
        "templates": (
            "真係唔該晒，{s}幫手整理好資料。",
            "嗰日人手緊張，{s}最後都冇幫手。",
            "約咗下晝兩點，{s}到而家仲未幫手。",
            "呢區涉及私隱，{s}唔准入去幫手。",
            "唔知{s}頭先有冇過嚟幫手呢？",
            "流程全自動化，{s}今次唔使幫手。",
        ),
        "neg_trap_reason": "Polite idiom '唔該晒' expresses thanks for completed help (ASSERTED), not '唔' negation.",
    },
    {
        "idiom": "不妨",
        "verb": "參考",
        "contexts": (
            ("市民申請前", "家長準備覆核時", "學生練習手語時"),
        ),
        "templates": (
            "{s}不妨參考官方雙語指南，肯定有幫助。",
            "{s}由頭到尾都冇參考官方指南。",
            "{s}拎咗連結但仲未參考份指南。",
            "{s}考試期間唔准參考任何筆記。",
            "{s}準備之前有冇參考過指引呀？",
            "{s}已經熟晒流程，唔使再參考指南。",
        ),
        "neg_trap_reason": "Idiom '不妨' gives positive encouragement (ASSERTED), not prohibition/negation.",
    },
    {
        "idiom": "不知不覺",
        "verb": "學識",
        "contexts": (
            ("婆婆睇手語新聞", "細路跟住動畫練習", "阿晴參與社區班"),
        ),
        "templates": (
            "{s}不知不覺已經學識五十個手語詞。",
            "{s}上完課都完全冇學識呢幾個詞。",
            "{s}剛起步，到而家仲未學識手語數字。",
            "{s}唔准亂跟錯誤示範去學識手勢。",
            "{s}練咗一個月，究竟學識咗未呀？",
            "{s}本身係母語者，唔使由頭學識。",
        ),
        "neg_trap_reason": "Idiom '不知不覺' means 'without noticing' (positive completion ASSERTED), not double negation.",
    },
    {
        "idiom": "無可厚非",
        "verb": "提出",
        "contexts": (
            ("居民就班次不足", "聾人觀眾就字幕太細", "病友就輪候時間"),
        ),
        "templates": (
            "{s}提出改善建議，絕對無可厚非。",
            "{s}會議上全程沉默，並冇提出建議。",
            "{s}草擬緊意見書，仲未提出建議。",
            "截止時間已過，{s}唔准再額外提出申請。",
            "{s}喺公聽會上有冇提出過意見呀？",
            "當局已自動落實，{s}唔使再重複提出。",
        ),
        "neg_trap_reason": "Idiom '無可厚非' means justifiable/reasonable (ASSERTED), not negated.",
    },
    {
        "idiom": "不約而同",
        "verb": "支持",
        "contexts": (
            ("三位社區代表", "在場多間聾人機構", "各位家屬委員"),
        ),
        "templates": (
            "{s}不約而同支持增設即時手語傳譯。",
            "{s}投票時一致反對，並冇支持方案。",
            "{s}仲考慮緊細節，暫時仲未支持方案。",
            "未經授權，{s}唔准以公職身分支持私營項目。",
            "{s}對呢項無障礙撥款係咪支持呀？",
            "動議已獲豁免表決，{s}唔使再表態支持。",
        ),
        "neg_trap_reason": "Idiom '不約而同' means 'in unison' (ASSERTED), never negated despite '不'.",
    },
    {
        "idiom": "不計其數",
        "verb": "受惠",
        "contexts": (
            ("全港視障與聽障長者", "參與免費體檢嘅街坊", "使用無障礙專線嘅市民"),
        ),
        "templates": (
            "新計劃推行後，{s}受惠人數不計其數。",
            "舊方案條件過高，{s}去年完全冇受惠。",
            "首階段剛展開，{s}到而家暫時仲未受惠。",
            "未核實資格前，{s}唔准重複申請受惠。",
            "唔知{s}今輪究竟有冇成功受惠呢？",
            "已有全額保障，{s}今次唔使再靠津貼受惠。",
        ),
        "neg_trap_reason": "Idiom '不計其數' means countless/vastly many (ASSERTED), not zero/negated.",
    },
)


def _build_trap_a_false_negation() -> list[CounterfactualItem]:
    items: list[CounterfactualItem] = []
    # 8 idioms x 3 contexts x 6 states = 144 rows
    for ii, spec in enumerate(_FALSE_NEGATION_SCENARIOS):
        idiom = spec["idiom"]
        verb = spec["verb"]
        contexts = spec["contexts"][0]
        templates = spec["templates"]
        for ci, subj in enumerate(contexts):
            pair_id = f"cf-a-idiom-{ii:02d}-ctx{ci}"
            for st_idx, tmpl in enumerate(templates):
                utt = tmpl.format(s=subj)
                if utt.count(verb) != 1:
                    raise ValueError(f"Trap A verb {verb!r} count != 1 in {utt!r}")
                gold_pos = (ii * 3 + ci * 2 + st_idx) % 6
                # Realistic hard-trap rejected label for PTS DPO
                if st_idx == 0:
                    rej_idx = STATUS_INDEX["NEGATED"]  # naive model sees 不/無/唔 -> NEGATED!
                    reason = spec["neg_trap_reason"]
                elif st_idx == 1:
                    rej_idx = STATUS_INDEX["ASSERTED"]
                    reason = "Real negation paired against false-negation idiom must stay NEGATED."
                elif st_idx == 2:
                    rej_idx = STATUS_INDEX["NEGATED"]
                    reason = "仲未 denotes NOT_YET, distinct from bare NEGATED."
                elif st_idx == 3:
                    rej_idx = STATUS_INDEX["NEGATED"]
                    reason = "唔准 denotes PROHIBITED, distinct from plain NEGATED."
                elif st_idx == 4:
                    rej_idx = STATUS_INDEX["ASSERTED"]
                    reason = "Polar question denotes UNSPECIFIED, not ASSERTED."
                else:
                    rej_idx = STATUS_INDEX["PROHIBITED"]
                    reason = "唔使 denotes NOT_REQUIRED, distinct from PROHIBITED."

                style_mode = (ii + ci + st_idx) % 4
                prompt, ans_letter, rej_letter, hard_fails = _format_six_way_status_qa(
                    utt, verb, st_idx, rej_idx, gold_pos, style_mode
                )
                oracle = VerifierOracle(
                    task_type="status_qa",
                    expected_letter=ans_letter,
                    expected_label=STATUS_TAGS[st_idx],
                    expected_status=STATUS_TAGS[st_idx],
                    hard_fail_letters=hard_fails,
                )
                items.append(
                    CounterfactualItem(
                        id=f"cf-a-{ii:02d}-c{ci}-s{st_idx}",
                        family="cf_false_neg_idiom",
                        trap_type="false_negation_idiom",
                        minimal_pair_id=pair_id,
                        flip_dimension=f"idiom:{idiom}->{STATUS_TAGS[st_idx]}",
                        utterance=utt,
                        target_action=verb,
                        prompt=prompt,
                        answer=ans_letter,
                        rejected_answer=rej_letter,
                        contrast_reason=reason,
                        oracle=oracle,
                    )
                )
    return items


# ---------------------------------------------------------------------------
# Trap Family (b): Double Negation (唔係唔食藥 / 並非不符合資格 / 不得不…) (144 rows)
# ---------------------------------------------------------------------------
_DOUBLE_NEG_SPECS: tuple[tuple[str, str, tuple[str, str], tuple[str, ...]], ...] = (
    (
        "唔係唔食藥",
        "食藥",
        ("阿伯", "婆婆"),
        (
            "{a}並唔係唔食藥，每日朝早都有準時食。",
            "{a}尋日成日都冇食藥，粒藥仲喺盒度。",
            "{a}今朝起身太忙，到而家都仲未食藥。",
            "空肚抽血之前，{a}絕對唔准食藥。",
            "請問{a}今朝有冇準時食藥呀？",
            "醫生停咗處方，{a}呢個禮拜唔使食藥。",
        ),
    ),
    (
        "並非不符合資格",
        "符合資格",
        ("申請人", "張女士"),
        (
            "經複檢後，{a}並非不符合資格，獲納入名單。",
            "由於入息超標，{a}確實並冇符合資格。",
            "補件仲核實緊，{a}暫時仲未符合資格。",
            "虛報紀錄下，{a}一律唔准視為符合資格。",
            "唔知{a}按新指引係咪符合資格呢？",
            "豁免類別自動獲批，{a}唔使重新符合資格。",
        ),
    ),
    (
        "不得不繳費",
        "繳費",
        ("業主", "商戶"),
        (
            "期限將至，{a}不得不繳費以免罰款。",
            "系統顯示{a}上月根本冇繳費。",
            "{a}收到帳單但截至今日仲未繳費。",
            "條碼未核實前，{a}唔准向該帳戶繳費。",
            "請問{a}今期有冇經銀行繳費呀？",
            "本季獲全數寬免，{a}完全唔使繳費。",
        ),
    ),
    (
        "不得不申報",
        "申報",
        ("納稅人", "受託人"),
        (
            "按法例要求，{a}不得不申報全部津貼。",
            "查冊顯示{a}去年並冇申報該筆款項。",
            "表格剛寄出，{a}到而家仲未申報。",
            "未確認金額前，{a}唔准胡亂申報數字。",
            "請問{a}今年有冇如實申報收入呀？",
            "低於免稅額，{a}今次唔使額外申報。",
        ),
    ),
    (
        "唔係唔跟進",
        "跟進",
        ("社工", "主任"),
        (
            "{a}唔係唔跟進，其實一早就聯絡咗院舍。",
            "紀錄寫明{a}上星期完全冇跟進個案。",
            "檔案啱啱轉過嚟，{a}暫時仲未跟進。",
            "涉及利益衝突，{a}唔准插手跟進此事。",
            "請問{a}尋日有冇跟進長者求助呀？",
            "個案已經結案，{a}唔使再繼續跟進。",
        ),
    ),
    (
        "並非不批准",
        "批准",
        ("委員會", "審批組"),
        (
            "{a}並非不批准申請，而係已正式批出撥款。",
            "{a}審議完畢，結果並冇批准該項計劃。",
            "評分仲計算緊，{a}暫時仲未批准申請。",
            "欠缺安全報告前，{a}唔准擅自批准工程。",
            "唔知{a}今日會議有冇批准撥款呢？",
            "小額項目自動生效，{a}唔使再逐項批准。",
        ),
    ),
    (
        "不得不暫停",
        "暫停",
        ("渡輪公司", "診所"),
        (
            "八號風球高懸，{a}不得不暫停下午服務。",
            "今日天朗氣清，{a}全程並冇暫停服務。",
            "雖然掛咗戒備信號，{a}暫時仲未暫停服務。",
            "緊急救助熱線全日運作，{a}唔准隨意暫停。",
            "請問{a}晏晝因為暴雨係咪暫停呀？",
            "後備電力正常，{a}今次唔使暫停運作。",
        ),
    ),
    (
        "唔係唔出席",
        "出席",
        ("陳醫生", "李議員"),
        (
            "{a}唔係唔出席，頭先已經入咗會議室。",
            "簽到簿顯示{a}尋日根本冇出席講座。",
            "會議就快開始，{a}到依家仲未出席。",
            "隔離期間，{a}絕對唔准親身出席聚會。",
            "請問{a}聽日記者會係咪會出席呀？",
            "今次屬自由參與，{a}唔使專登出席。",
        ),
    ),
    (
        "並非不接納",
        "接納",
        ("局方", "醫院"),
        (
            "{a}並非不接納市民訴求，已採納多項建議。",
            "{a}經評估後，並冇接納呢份修訂方案。",
            "諮詢期仲未完，{a}暫時仲未接納方案。",
            "匿名投訴證據不足，{a}唔准直接接納。",
            "請問{a}最終有冇接納社區組織建議呀？",
            "舊條文已廢除，{a}唔使再討論接納與否。",
        ),
    ),
    (
        "不得不改期",
        "改期",
        ("主辦單位", "專科中心"),
        (
            "場地電力搶修，{a}不得不改期至下週。",
            "天氣穩定，{a}今次並冇改期如常舉行。",
            "仲等緊天文台消息，{a}暫時仲未改期。",
            "法定截數日固定，{a}唔准擅自改期。",
            "請問{a}個手語工作坊有冇改期呀？",
            "室內場館不受影響，{a}完全唔使改期。",
        ),
    ),
    (
        "唔係唔幫手",
        "幫手",
        ("舅父", "阿健"),
        (
            "{a}唔係唔幫手，其實啱啱幫完婆婆填表。",
            "{a}嗰陣唔喺香港，所以完全冇幫手。",
            "{a}答應咗晏晝過嚟，但暫時仲未幫手。",
            "傷口剛縫針，{a}千祈唔好勉強幫手。",
            "請問{a}頭先有冇入去幫手呀？",
            "人手非常充足，{a}今日唔使幫手。",
        ),
    ),
    (
        "不得不補辦",
        "補辦",
        ("持證人", "旅客"),
        (
            "證件過期太久，{a}不得不補辦新證。",
            "舊證依然有效，{a}所以並冇補辦。",
            "預約仲排緊隊，{a}到而家仲未補辦。",
            "遺失報案未完成前，{a}唔准提早補辦。",
            "請問{a}上星期有冇去中心補辦證件呀？",
            "系統自動續期兩年，{a}唔使親身補辦。",
        ),
    ),
)


def _build_trap_b_double_negation() -> list[CounterfactualItem]:
    items: list[CounterfactualItem] = []
    # 12 patterns x 2 actors x 6 states = 144 rows
    for pi, (pattern_name, verb, actors, templates) in enumerate(_DOUBLE_NEG_SPECS):
        for ai, actor in enumerate(actors):
            pair_id = f"cf-b-dblneg-{pi:02d}-a{ai}"
            for st_idx, tmpl in enumerate(templates):
                utt = tmpl.format(a=actor)
                if utt.count(verb) != 1:
                    raise ValueError(f"Trap B verb {verb!r} count != 1 in {utt!r}")
                gold_pos = (pi * 2 + ai * 3 + st_idx) % 6
                if st_idx == 0:
                    rej_idx = STATUS_INDEX["NEGATED"]
                    reason = f"Double negation '{pattern_name}' resolves to ASSERTED/obligated, not NEGATED."
                elif st_idx == 1:
                    rej_idx = STATUS_INDEX["ASSERTED"]
                    reason = "Single negation minimal twin must be classified as NEGATED."
                elif st_idx == 2:
                    rej_idx = STATUS_INDEX["NEGATED"]
                    reason = "仲未 denotes NOT_YET, distinct from bare NEGATED."
                elif st_idx == 3:
                    rej_idx = STATUS_INDEX["NOT_REQUIRED"]
                    reason = "唔准 / 千祈唔好 denotes PROHIBITED, not optional."
                elif st_idx == 4:
                    rej_idx = STATUS_INDEX["ASSERTED"]
                    reason = "Interrogative sentence leaves outcome UNSPECIFIED."
                else:
                    rej_idx = STATUS_INDEX["NEGATED"]
                    reason = "唔使 denotes NOT_REQUIRED, distinct from NEGATED."

                style_mode = (pi + ai + st_idx) % 4
                prompt, ans_letter, rej_letter, hard_fails = _format_six_way_status_qa(
                    utt, verb, st_idx, rej_idx, gold_pos, style_mode
                )
                oracle = VerifierOracle(
                    task_type="status_qa",
                    expected_letter=ans_letter,
                    expected_label=STATUS_TAGS[st_idx],
                    expected_status=STATUS_TAGS[st_idx],
                    hard_fail_letters=hard_fails,
                )
                items.append(
                    CounterfactualItem(
                        id=f"cf-b-{pi:02d}-a{ai}-s{st_idx}",
                        family="cf_double_negation",
                        trap_type="double_negation",
                        minimal_pair_id=pair_id,
                        flip_dimension=f"double_neg:{pattern_name}->{STATUS_TAGS[st_idx]}",
                        utterance=utt,
                        target_action=verb,
                        prompt=prompt,
                        answer=ans_letter,
                        rejected_answer=rej_letter,
                        contrast_reason=reason,
                        oracle=oracle,
                    )
                )
    return items


# ---------------------------------------------------------------------------
# Trap Family (c): Unless / Concessive Conditionals (除非…否則…, 即使…仍須…) (144 rows)
# ---------------------------------------------------------------------------
_CONDITIONAL_SPECS: tuple[tuple[str, str, tuple[str, str], tuple[str, ...]], ...] = (
    (
        "即使仍須報稅",
        "報稅",
        ("陳先生", "自僱人士"),
        (
            "即使今年收入減少，{a}仍須按時報稅。",
            "{a}上個課稅年度完全冇報稅。",
            "截數日快到，{a}到而家仲未報稅。",
            "未經會計核對，{a}唔准亂填數字報稅。",
            "除非{a}主動報稅，否則唔會獲發退稅單。",
            "只要入息低於上限，{a}今年就唔使報稅。",
        ),
    ),
    (
        "即使仍須驗血",
        "驗血",
        ("長者", "阿明"),
        (
            "即使症狀緩和，{a}仍須定期返診所驗血。",
            "上月覆檢時，{a}並冇做過任何驗血。",
            "化驗單已經開好，{a}暫時仲未去驗血。",
            "進食油膩早餐後，{a}今朝唔准做空腹驗血。",
            "除非{a}完成驗血，否則醫生未能調校劑量。",
            "只要上週報告正常，{a}今次就唔使再驗血。",
        ),
    ),
    (
        "即使仍須續保",
        "續保",
        ("車主", "林小姐"),
        (
            "即使保費上調，{a}仍須按規定續保。",
            "保單屆滿後，{a}今年根本冇續保。",
            "到期日係星期五，{a}暫時仲未續保。",
            "車輛報廢後，{a}唔准再以舊牌照續保。",
            "除非{a}提前續保，否則下月保障會失效。",
            "只要車輛已註銷，{a}就唔使再辦理續保。",
        ),
    ),
    (
        "即使仍須預約",
        "預約",
        ("街坊", "表妹"),
        (
            "即使持有長者咭，{a}仍須網上預約時段。",
            "{a}尋日直接行入診所，並冇提前預約。",
            "電話一路唔通，{a}到而家都仲未預約。",
            "非合資格情況下，{a}唔准佔用優先通道預約。",
            "除非{a}提早預約，否則即場未必有籌。",
            "只要屬緊急求診，{a}就唔使預先預約。",
        ),
    ),
    (
        "即使仍須核對",
        "核對",
        ("職員", "主任"),
        (
            "即使系統自動匯入，{a}仍須人手核對金額。",
            "出帳前趕時間，{a}根本冇核對收據。",
            "單據放喺枱面，{a}暫時仲未核對。",
            "未獲主管授權，{a}唔准翻查機密帳簿核對。",
            "除非{a}逐項核對，否則報告唔可以發出。",
            "只要已獲審計簽發，{a}就唔使重複核對。",
        ),
    ),
    (
        "即使仍須接種",
        "接種",
        ("醫護人員", "阿晴"),
        (
            "即使上年打過針，{a}今季仍須再次接種。",
            "紀錄顯示{a}今年完全冇接種流感疫苗。",
            "診所剛到新貨，{a}到依家仲未接種。",
            "發高燒期間，{a}千祈唔好貿然接種。",
            "除非{a}完成接種，否則未能獲發健康證明。",
            "只要體內抗體足夠，{a}今輪就唔使接種。",
        ),
    ),
    (
        "即使仍須留院",
        "留院",
        ("病人", "公公"),
        (
            "即使退咗燒，{a}今晚仍須留院觀察。",
            "急症檢查完畢，{a}尋晚並冇留院。",
            "仲等緊病房床位，{a}暫時仲未正式留院。",
            "隔離病房滿額，非緊急情況下{a}唔准安排留院。",
            "除非{a}同意留院，否則無法做通宵監測。",
            "只要血壓回穩，{a}今晚就唔使留院。",
        ),
    ),
    (
        "即使仍須備份",
        "備份",
        ("工程師", "阿軒"),
        (
            "即使雲端已同步，{a}仍須離線備份語料。",
            "升級前太急，{a}尋日根本冇備份數據。",
            "硬碟剛接好，{a}暫時仲未完成備份。",
            "個人私隱檔案，{a}唔准隨便備份到公用電腦。",
            "除非{a}做好備份，否則唔可以重裝系統。",
            "只要自動快照成功，{a}今晚就唔使手動備份。",
        ),
    ),
    (
        "即使仍須陪診",
        "陪診",
        ("義工", "阿雯"),
        (
            "即使落大雨，{a}今朝仍須按約陪診。",
            "因臨時病假，{a}上星期冇去陪診。",
            "仲搭緊巴士過去，{a}暫時仲未到場陪診。",
            "發燒咳嗽期間，{a}唔准入病房陪診。",
            "除非{a}提早報名陪診，否則中心會另派人手。",
            "只要家屬親身陪同，{a}今次就唔使陪診。",
        ),
    ),
    (
        "即使仍須量血壓",
        "量血壓",
        ("婆婆", "阿芳"),
        (
            "即使冇頭暈，{a}每日仍須早晚量血壓。",
            "放假去旅行嗰幾日，{a}完全冇量血壓。",
            "食完早餐剛坐低，{a}暫時仲未量血壓。",
            "劇烈運動完即刻，{a}唔准量血壓以免失準。",
            "除非{a}每日量血壓，否則難以追蹤藥效。",
            "只要儀器校準中，{a}呢個鐘頭就唔使量血壓。",
        ),
    ),
    (
        "即使仍須填表",
        "填表",
        ("家長", "學生"),
        (
            "即使去年申請過，{a}今年仍須重新填表。",
            "上輪資助期間，{a}根本冇填表申請。",
            "仲核實緊住址證明，{a}暫時仲未填表。",
            "未獲授權時，{a}唔准自行代人填表。",
            "除非{a}準時填表，否則會錯過今期津貼。",
            "只要自動續領獲批，{a}今年就唔使再填表。",
        ),
    ),
    (
        "即使仍須列印",
        "列印",
        ("秘書", "阿朗"),
        (
            "即使已經寄出電郵，{a}仍須列印正本存檔。",
            "部機壞咗，{a}尋日完全冇列印會議紀錄。",
            "仲排版緊最後一頁，{a}暫時仲未列印。",
            "機密合約草稿，{a}唔准喺公用印表機列印。",
            "除非{a}親自列印，否則無法帶去現場派發。",
            "只要全面改用電子版，{a}今後就唔使列印。",
        ),
    ),
)


def _build_trap_c_conditional_concessive() -> list[CounterfactualItem]:
    items: list[CounterfactualItem] = []
    # 12 patterns x 2 actors x 6 states = 144 rows
    for pi, (name, verb, actors, templates) in enumerate(_CONDITIONAL_SPECS):
        for ai, actor in enumerate(actors):
            pair_id = f"cf-c-cond-{pi:02d}-a{ai}"
            for st_idx, tmpl in enumerate(templates):
                utt = tmpl.format(a=actor)
                if utt.count(verb) != 1:
                    raise ValueError(f"Trap C verb {verb!r} count != 1 in {utt!r}")
                gold_pos = (pi * 3 + ai * 2 + st_idx) % 6
                if st_idx == 0:
                    rej_idx = STATUS_INDEX["NOT_REQUIRED"]
                    reason = "Concessive '即使…仍須…' affirms obligation holds (ASSERTED), not cancelled."
                elif st_idx == 1:
                    rej_idx = STATUS_INDEX["NOT_YET"]
                    reason = "Plain negation '冇' is NEGATED, not NOT_YET."
                elif st_idx == 2:
                    rej_idx = STATUS_INDEX["NEGATED"]
                    reason = "'暫時仲未' is aspectual NOT_YET, not bare NEGATED."
                elif st_idx == 3:
                    rej_idx = STATUS_INDEX["NOT_REQUIRED"]
                    reason = "'唔准 / 千祈唔好' is PROHIBITED, not optional."
                elif st_idx == 4:
                    rej_idx = STATUS_INDEX["NEGATED"]
                    reason = "Unless-clause '除非…否則…' leaves target action conditional/UNSPECIFIED, not NEGATED."
                else:
                    rej_idx = STATUS_INDEX["PROHIBITED"]
                    reason = "'只要…就唔使…' denotes NOT_REQUIRED exemption, not PROHIBITED."

                style_mode = (pi + ai + st_idx) % 4
                prompt, ans_letter, rej_letter, hard_fails = _format_six_way_status_qa(
                    utt, verb, st_idx, rej_idx, gold_pos, style_mode
                )
                oracle = VerifierOracle(
                    task_type="status_qa",
                    expected_letter=ans_letter,
                    expected_label=STATUS_TAGS[st_idx],
                    expected_status=STATUS_TAGS[st_idx],
                    hard_fail_letters=hard_fails,
                )
                items.append(
                    CounterfactualItem(
                        id=f"cf-c-{pi:02d}-a{ai}-s{st_idx}",
                        family="cf_conditional_concessive",
                        trap_type="conditional_concessive",
                        minimal_pair_id=pair_id,
                        flip_dimension=f"cond:{name}->{STATUS_TAGS[st_idx]}",
                        utterance=utt,
                        target_action=verb,
                        prompt=prompt,
                        answer=ans_letter,
                        rejected_answer=rej_letter,
                        contrast_reason=reason,
                        oracle=oracle,
                    )
                )
    return items


# ---------------------------------------------------------------------------
# Trap Family (d): A-not-A & Polar Questions vs Declarative "仲未。" / "冇…" (144 rows)
# ---------------------------------------------------------------------------
_POLAR_ACTIONS: tuple[tuple[str, str, str], ...] = (
    ("食", "血壓藥", "阿明"),
    ("飲", "老火湯", "婆婆"),
    ("去", "專科診所", "阿芳"),
    ("填", "申請表", "阿健"),
    ("續", "醫療保單", "大佬"),
    ("驗", "空腹血糖", "表妹"),
    ("報", "薪俸稅", "姑姐"),
    ("換", "助聽器電池", "公公"),
)


def _build_trap_d_polar_a_not_a() -> list[CounterfactualItem]:
    items: list[CounterfactualItem] = []
    # 8 actions x 3 styles (A-not-A, 有冇, 咗…未呀 + standalone "仲未。") x 6 states = 144 rows
    for ai, (v, obj, actor) in enumerate(_POLAR_ACTIONS):
        tail = v + obj
        style_sets = (
            # Style 0: A-not-A question (`V唔V…?`) contrasted with `仲未。` ellipsis & `冇…`
            (
                f"{actor}已經{v}咗{obj}喇。",
                f"{actor}尋日根本冇{tail}。",
                f"問：{actor}{v}咗{obj}未呀？答：仲未。",
                f"{actor}千祈唔好{tail}。",
                f"{actor}今日{v}唔{v}{obj}？",
                f"{actor}今日唔使{tail}。",
            ),
            # Style 1: `有冇…?` polar question contrasted with short `仲未` & `無`
            (
                f"{actor}今朝確實有{tail}。",
                f"{actor}嗰陣真係冇{tail}喎。",
                f"{actor}對{tail}呢件事答得好清楚：仲未。",
                f"{actor}未經指示唔准{tail}。",
                f"{actor}頭先到底有冇{tail}？",
                f"{actor}今次完全唔需要{tail}。",
            ),
            # Style 2: `…咗…未呀？` aspectual polar question contrasted with `到而家都仲未` & `從來冇`
            (
                f"{actor}頭先順利{v}好{obj}㗎喇。",
                f"{actor}由頭到尾都冇{tail}。",
                f"{actor}到而家都仲未{tail}。",
                f"記住，{actor}絕對唔可以{tail}。",
                f"{actor}{v}咗{obj}未呀？",
                f"{actor}今朝完全唔駛{tail}㗎。",
            ),
        )
        for si, group in enumerate(style_sets):
            pair_id = f"cf-d-polar-{ai:02d}-st{si}"
            for st_idx, utt in enumerate(group):
                # Note: in A-not-A (`食唔食血壓藥？`), verb appears twice intentionally!
                if si == 0 and st_idx == 4:
                    if utt.count(v) != 2:
                        raise ValueError(f"Expected A-not-A double verb in {utt!r}")
                else:
                    if utt.count(v) < 1:
                        raise ValueError(f"Missing verb {v!r} in {utt!r}")
                gold_pos = (ai * 3 + si * 2 + st_idx) % 6
                if st_idx == 4:
                    rej_idx = STATUS_INDEX["NEGATED"]
                    reason = "A-not-A / 有冇 / 咗…未呀 polar question is UNSPECIFIED, never NEGATED."
                elif st_idx == 2:
                    rej_idx = STATUS_INDEX["ASSERTED"] if "仲未。" in utt else STATUS_INDEX["NEGATED"]
                    reason = "Declarative '仲未。' / '仲未…' is NOT_YET (never stripped into ASSERTED or collapsed to NEGATED)."
                elif st_idx == 1:
                    rej_idx = STATUS_INDEX["NOT_YET"]
                    reason = "Declarative '冇…' is pure NEGATED, distinct from NOT_YET."
                elif st_idx == 0:
                    rej_idx = STATUS_INDEX["UNSPECIFIED"]
                    reason = "Affirmative declarative is ASSERTED."
                elif st_idx == 3:
                    rej_idx = STATUS_INDEX["NEGATED"]
                    reason = "Prohibition is PROHIBITED, not bare NEGATED."
                else:
                    rej_idx = STATUS_INDEX["PROHIBITED"]
                    reason = "唔使 / 唔需要 is NOT_REQUIRED, distinct from PROHIBITED."

                style_mode = (ai + si + st_idx) % 4
                prompt, ans_letter, rej_letter, hard_fails = _format_six_way_status_qa(
                    utt, v, st_idx, rej_idx, gold_pos, style_mode
                )
                oracle = VerifierOracle(
                    task_type="status_qa",
                    expected_letter=ans_letter,
                    expected_label=STATUS_TAGS[st_idx],
                    expected_status=STATUS_TAGS[st_idx],
                    hard_fail_letters=hard_fails,
                )
                items.append(
                    CounterfactualItem(
                        id=f"cf-d-{ai:02d}-st{si}-s{st_idx}",
                        family="cf_polar_a_not_a",
                        trap_type="polar_and_a_not_a",
                        minimal_pair_id=pair_id,
                        flip_dimension=f"polar_s{si}->{STATUS_TAGS[st_idx]}",
                        utterance=utt,
                        target_action=v,
                        prompt=prompt,
                        answer=ans_letter,
                        rejected_answer=rej_letter,
                        contrast_reason=reason,
                        oracle=oracle,
                    )
                )
    return items


# ---------------------------------------------------------------------------
# Trap Family (e1): Reversible HKSL Active vs Cantonese Passive (被 / 畀) (72 rows)
# ---------------------------------------------------------------------------
_REVERSIBLE_ROLE_PAIRS: tuple[tuple[str, str, str, str], ...] = (
    ("醫生", "病人", "轉介", "去專科"),
    ("護士", "長者", "照顧", "兩日"),
    ("社工", "市民", "協助", "填表"),
    ("職員", "申請人", "審核", "資料"),
    ("老師", "學生", "指導", "手語"),
    ("律師", "當事人", "代表", "出庭"),
    ("師傅", "學徒", "教導", "操作"),
    ("經理", "同事", "安排", "更表"),
    ("藥劑師", "病友", "講解", "用法"),
    ("治療師", "傷者", "評估", "進度"),
    ("義工", "婆婆", "陪伴", "散步"),
    ("鄰居", "屋主", "提醒", "熄火"),
)


def _format_role_qa(
    utterance: str,
    verb: str,
    entity_a: str,
    entity_b: str,
    gold_option_idx: int,
    rejected_option_idx: int,
    target_letter_pos: int,
) -> tuple[str, str, str, tuple[str, ...]]:
    """6-way reversible active/passive role-assignment QA with exact cyclic A-F balance."""
    # Canonical 6 role+polarity interpretations:
    # 0: AGENT=A, PATIENT=B, ASSERTED
    # 1: AGENT=B, PATIENT=A, ASSERTED
    # 2: AGENT=A, PATIENT=B, NOT_YET
    # 3: AGENT=B, PATIENT=A, NOT_YET
    # 4: AGENT=A, PATIENT=B, NEGATED
    # 5: AGENT=B, PATIENT=A, NEGATED
    options = (
        f"施事者係「{entity_a}」，受事者係「{entity_b}」（肯定發生）。",
        f"施事者係「{entity_b}」，受事者係「{entity_a}」（肯定發生）。",
        f"施事者係「{entity_a}」，受事者係「{entity_b}」（截至而家仲未發生）。",
        f"施事者係「{entity_b}」，受事者係「{entity_a}」（截至而家仲未發生）。",
        f"施事者係「{entity_a}」，受事者係「{entity_b}」（明確否定冇發生）。",
        f"施事者係「{entity_b}」，受事者係「{entity_a}」（明確否定冇發生）。",
    )
    shift = (gold_option_idx - target_letter_pos) % 6
    perm = tuple((pos + shift) % 6 for pos in range(6))
    gold_letter = LETTERS[target_letter_pos]
    rej_letter = LETTERS[perm.index(rejected_option_idx)]
    # All non-gold role/polarity flips are HARPO hard failures
    hard_fails = tuple(LETTERS[pos] for pos in range(6) if pos != target_letter_pos)

    lines = [
        "判斷下面句子中嘅施事者（主動做動作一方）、受事者（接受動作一方）同事件狀態（特別留意粵語被動詞「畀／被」）。只答一個大楷英文字母 A-F。",
        f"原句：{utterance}",
        f"目標動作：【{verb}】",
    ]
    for pos, opt_idx in enumerate(perm):
        lines.append(f"{LETTERS[pos]}. {options[opt_idx]}")
    return "\n".join(lines), gold_letter, rej_letter, hard_fails


def _build_trap_e1_passive_roles() -> list[CounterfactualItem]:
    items: list[CounterfactualItem] = []
    # 12 pairs x 6 reversible active/passive/status variants = 72 rows
    for pi, (a, b, verb, tail) in enumerate(_REVERSIBLE_ROLE_PAIRS):
        pair_id = f"cf-e1-role-{pi:02d}"
        variants = (
            # (utterance, gold_opt_idx, rej_opt_idx, agent, patient, voice, status, reason)
            (f"{a}{verb}{b}{tail}。", 0, 1, a, b, "ACTIVE", "ASSERTED", "Active SVO: first noun is AGENT."),
            (f"{b}畀{a}{verb}{tail}。", 0, 1, a, b, "PASSIVE_BEI2", "ASSERTED", "Cantonese passive 'B畀A+V': A is AGENT and B is PATIENT (must not invert!)."),
            (f"{b}被{a}{verb}{tail}。", 0, 1, a, b, "PASSIVE_BEI6", "ASSERTED", "Formal passive 'B被A+V': A is AGENT and B is PATIENT."),
            (f"{b}{verb}{a}{tail}。", 1, 0, b, a, "ACTIVE_REVERSED", "ASSERTED", "Reversed active SVO flips AGENT to B and PATIENT to A."),
            (f"{b}仲未畀{a}{verb}{tail}。", 2, 3, a, b, "PASSIVE_NOT_YET", "NOT_YET", "Passive + 仲未 keeps A as AGENT and status as NOT_YET."),
            (f"{b}尋日冇畀{a}{verb}{tail}。", 4, 5, a, b, "PASSIVE_NEGATED", "NEGATED", "Passive + 冇 keeps A as AGENT and status as NEGATED."),
        )
        for vi, (utt, g_idx, r_idx, agent, patient, voice, status, reason) in enumerate(variants):
            gold_pos = (pi * 5 + vi) % 6
            prompt, ans_letter, rej_letter, hard_fails = _format_role_qa(
                utt, verb, a, b, g_idx, r_idx, gold_pos
            )
            oracle = VerifierOracle(
                task_type="role_qa",
                expected_letter=ans_letter,
                expected_label=f"AGENT={agent}|PATIENT={patient}|STATUS={status}",
                expected_status=status,
                expected_agent=agent,
                expected_patient=patient,
                expected_voice=voice,
                hard_fail_letters=hard_fails,
            )
            items.append(
                CounterfactualItem(
                    id=f"cf-e1-{pi:02d}-v{vi}",
                    family="cf_passive_role",
                    trap_type="passive_role_and_numeral",
                    minimal_pair_id=pair_id,
                    flip_dimension=f"voice:{voice}:{agent}->{patient}",
                    utterance=utt,
                    target_action=verb,
                    prompt=prompt,
                    answer=ans_letter,
                    rejected_answer=rej_letter,
                    contrast_reason=reason,
                    oracle=oracle,
                )
            )
    return items


# ---------------------------------------------------------------------------
# Trap Family (e2): HKSL Numeral / HKD / Currency / Date Minimal Pairs (96 rows)
# ---------------------------------------------------------------------------
# 24 minimal pairs x 2 sides (A & counterfactual twin B) = 48 specs -> x 2 frames = 96 rows
_NUMERAL_PAIR_SPECS: tuple[dict[str, Any], ...] = (
    # Digit reversal traps (56/65, 12/21, 37/73, 48/84, 19/91, 28/82, 78/87, 123/132)
    {
        "pair": "digit_56_65",
        "a": ("巴士56號線今朝改道。", "56", None, ("65", "560", "650", "506", "605")),
        "b": ("巴士65號線今朝改道。", "65", None, ("56", "650", "560", "605", "506")),
        "reason": "Digit-reversal minimal pair 56 vs 65 must preserve exact digit order.",
    },
    {
        "pair": "digit_12_21",
        "a": ("診所安排佢排第12號籌。", "12", None, ("21", "120", "210", "102", "201")),
        "b": ("診所安排佢排第21號籌。", "21", None, ("12", "210", "120", "201", "102")),
        "reason": "Digit-reversal minimal pair 12 vs 21 (HKSL teen vs twenty-one).",
    },
    {
        "pair": "digit_37_73",
        "a": ("活動名額一共37個。", "37", None, ("73", "370", "730", "307", "703")),
        "b": ("活動名額一共73個。", "73", None, ("37", "730", "370", "703", "307")),
        "reason": "Digit-reversal minimal pair 37 vs 73.",
    },
    {
        "pair": "digit_48_84",
        "a": ("長者中心位於48號鋪。", "48", None, ("84", "480", "840", "408", "804")),
        "b": ("長者中心位於84號鋪。", "84", None, ("48", "840", "480", "804", "408")),
        "reason": "Digit-reversal minimal pair 48 vs 84.",
    },
    {
        "pair": "digit_19_91",
        "a": ("手語班總共有19位學員。", "19", None, ("91", "190", "910", "109", "901")),
        "b": ("手語班總共有91位學員。", "91", None, ("19", "910", "190", "901", "109")),
        "reason": "Digit-reversal minimal pair 19 vs 91.",
    },
    {
        "pair": "digit_28_82",
        "a": ("今次免費體檢限時廿八日。", "28", None, ("82", "280", "820", "208", "802")),
        "b": ("今次免費體檢限時八十二日。", "82", None, ("28", "820", "280", "802", "208")),
        "reason": "Cantonese numeral '廿八' (28) vs '八十二' (82).",
    },
    {
        "pair": "digit_78_87",
        "a": ("專線小巴78號直達醫院。", "78", None, ("87", "780", "870", "708", "807")),
        "b": ("專線小巴87號直達醫院。", "87", None, ("78", "870", "780", "807", "708")),
        "reason": "Digit-reversal minimal pair 78 vs 87.",
    },
    {
        "pair": "digit_123_132",
        "a": ("法例第123條下月生效。", "123", None, ("132", "1123", "213", "321", "1023")),
        "b": ("法例第132條下月生效。", "132", None, ("123", "1132", "312", "231", "1032")),
        "reason": "Separating 百_UNIT prevents '123' corruption (100+23 vs 132).",
    },
    # HKD comma / magnitude traps (HK$12,500 vs HK$250,000, etc.)
    {
        "pair": "hkd_12500_250000",
        "a": ("呢項無障礙津貼上限係HK$12,500。", "12500", "HKD", ("HKD 250000", "HKD 12", "HKD 1250", "USD 12500", "HKD 125000")),
        "b": ("呢項無障礙津貼上限係HK$250,000。", "250000", "HKD", ("HKD 12500", "HKD 250", "HKD 25000", "USD 250000", "HKD 2500")),
        "reason": "Comma-separated HKD amounts HK$12,500 vs HK$250,000 must never truncate at comma or >99,999.",
    },
    {
        "pair": "hkd_1500_15000",
        "a": ("長者牙科資助額係HK$1,500。", "1500", "HKD", ("HKD 15000", "HKD 150", "HKD 150000", "USD 1500", "HKD 1050")),
        "b": ("長者牙科資助額係HK$15,000。", "15000", "HKD", ("HKD 1500", "HKD 150000", "HKD 150", "USD 15000", "HKD 10500")),
        "reason": "Order-of-magnitude trap HK$1,500 vs HK$15,000.",
    },
    {
        "pair": "hkd_38000_380000",
        "a": ("機構獲批首期撥款HK$38,000。", "38000", "HKD", ("HKD 380000", "HKD 3800", "HKD 83000", "USD 38000", "HKD 38")),
        "b": ("機構獲批首期撥款HK$380,000。", "380000", "HKD", ("HKD 38000", "HKD 380", "HKD 830000", "USD 380000", "HKD 3800")),
        "reason": "Order-of-magnitude trap HK$38,000 vs HK$380,000.",
    },
    {
        "pair": "hkd_120000_12000",
        "a": ("新儀器採購預算為HK$120,000。", "120000", "HKD", ("HKD 12000", "HKD 120", "HKD 210000", "USD 120000", "HKD 1200")),
        "b": ("新儀器採購預算為HK$12,000。", "12000", "HKD", ("HKD 120000", "HKD 1200", "HKD 21000", "USD 12000", "HKD 12")),
        "reason": "Order-of-magnitude trap HK$120,000 vs HK$12,000.",
    },
    # Currency minimal pairs (US$50 vs HK$50, etc.)
    {
        "pair": "cur_us50_hk50",
        "a": ("登記手續費標明為US$50。", "50", "USD", ("HKD 50", "USD 500", "EUR 50", "CNY 50", "USD 5")),
        "b": ("登記手續費標明為HK$50。", "50", "HKD", ("USD 50", "HKD 500", "EUR 50", "CNY 50", "HKD 5")),
        "reason": "Currency identity trap US$50 vs HK$50 must NEVER relabel USD as HKD.",
    },
    {
        "pair": "cur_us1200_hk1200",
        "a": ("海外會議報名費為US$1,200。", "1200", "USD", ("HKD 1200", "USD 12000", "USD 120", "EUR 1200", "CNY 1200")),
        "b": ("本地會議報名費為HK$1,200。", "1200", "HKD", ("USD 1200", "HKD 12000", "HKD 120", "EUR 1200", "CNY 1200")),
        "reason": "Currency identity trap US$1,200 vs HK$1,200.",
    },
    {
        "pair": "cur_eur250_hk250",
        "a": ("國際手語詞典授權費係EUR 250。", "250", "EUR", ("HKD 250", "USD 250", "EUR 2500", "EUR 520", "CNY 250")),
        "b": ("本地手語詞典工本費係HK$250。", "250", "HKD", ("EUR 250", "USD 250", "HKD 2500", "HKD 520", "CNY 250")),
        "reason": "Currency identity trap EUR 250 vs HK$250.",
    },
    {
        "pair": "cur_cny800_hk800",
        "a": ("跨境化驗費用係CNY 800。", "800", "CNY", ("HKD 800", "USD 800", "CNY 8000", "CNY 80", "EUR 800")),
        "b": ("本港化驗費用係HK$800。", "800", "HKD", ("CNY 800", "USD 800", "HKD 8000", "HKD 80", "EUR 800")),
        "reason": "Currency identity trap CNY 800 vs HK$800.",
    },
    # Cantonese shorthand numeral traps (兩萬五 vs 兩萬零五, etc.)
    {
        "pair": "yue_25000_20005",
        "a": ("入息上限為兩萬五港元。", "25000", "HKD", ("HKD 20005", "HKD 2500", "HKD 20500", "HKD 52000", "USD 25000")),
        "b": ("入息上限為兩萬零五港元。", "20005", "HKD", ("HKD 25000", "HKD 2005", "HKD 20500", "HKD 20050", "USD 20005")),
        "reason": "Cantonese shorthand '兩萬五' (25,000) vs explicit zero '兩萬零五' (20,005).",
    },
    {
        "pair": "yue_32000_30002",
        "a": ("季度資助總額係三萬二港元。", "32000", "HKD", ("HKD 30002", "HKD 3200", "HKD 30200", "HKD 23000", "USD 32000")),
        "b": ("季度資助總額係三萬零二港元。", "30002", "HKD", ("HKD 32000", "HKD 3002", "HKD 30200", "HKD 30020", "USD 30002")),
        "reason": "Cantonese shorthand '三萬二' (32,000) vs '三萬零二' (30,002).",
    },
    {
        "pair": "yue_18000_10008",
        "a": ("家庭資產限額為一萬八港元。", "18000", "HKD", ("HKD 10008", "HKD 1800", "HKD 10800", "HKD 81000", "USD 18000")),
        "b": ("家庭資產限額為一萬零八港元。", "10008", "HKD", ("HKD 18000", "HKD 1008", "HKD 10800", "HKD 10080", "USD 10008")),
        "reason": "Cantonese shorthand '一萬八' (18,000) vs '一萬零八' (10,008).",
    },
    {
        "pair": "yue_4500_4005",
        "a": ("助聽器補貼額係四千五港元。", "4500", "HKD", ("HKD 4005", "HKD 450", "HKD 4050", "HKD 5400", "USD 4500")),
        "b": ("助聽器補貼額係四千零五港元。", "4005", "HKD", ("HKD 4500", "HKD 405", "HKD 4050", "HKD 45000", "USD 4005")),
        "reason": "Cantonese shorthand '四千五' (4,500) vs '四千零五' (4,005).",
    },
    # Date / signed percentage / clause minimal pairs
    {
        "pair": "date_1218_1228",
        "a": ("申請截止日期係2026-12-18。", "2026-12-18", None, ("2026-12-28", "2026-11-18", "2026-12-08", "2025-12-18", "2026-02-18")),
        "b": ("申請截止日期係2026-12-28。", "2026-12-28", None, ("2026-12-18", "2026-11-28", "2026-12-08", "2025-12-28", "2026-02-28")),
        "reason": "ISO date minimal pair 2026-12-18 vs 2026-12-28.",
    },
    {
        "pair": "date_0512_0521",
        "a": ("疫苗接種日定於2026-05-12。", "2026-05-12", None, ("2026-05-21", "2026-12-05", "2026-05-02", "2025-05-12", "2026-06-12")),
        "b": ("疫苗接種日定於2026-05-21。", "2026-05-21", None, ("2026-05-12", "2026-12-21", "2026-05-01", "2025-05-21", "2026-06-21")),
        "reason": "ISO date digit-swap minimal pair 2026-05-12 vs 2026-05-21.",
    },
    {
        "pair": "pct_pos155_neg155",
        "a": ("本季無障礙使用率上升+15.5%。", "+15.5%", None, ("-15.5%", "+1.55%", "+51.5%", "-1.55%", "+155%")),
        "b": ("本季投訴個案錄得-15.5%。", "-15.5%", None, ("+15.5%", "-1.55%", "-51.5%", "+1.55%", "-155%")),
        "reason": "Signed percentage minimal pair +15.5% vs -15.5%.",
    },
    {
        "pair": "clause_10B_108",
        "a": ("豁免安排載於條例第10B條。", "10B", None, ("108", "10D", "18B", "100B", "10A")),
        "b": ("豁免安排載於條例第108條。", "108", None, ("10B", "180", "1008", "108B", "801")),
        "reason": "Alphanumeric legal clause minimal pair 第10B條 vs 第108條 (B vs 8 OCR/sign confusion).",
    },
)


def _format_numeral_qa(
    utterance: str,
    canonical_value: str,
    currency: str | None,
    distractors: tuple[str, ...],
    target_letter_pos: int,
    use_en_prompt: bool,
) -> tuple[str, str, str, str, tuple[str, ...]]:
    gold_display = f"{currency} {canonical_value}" if currency else canonical_value
    all_opts = (gold_display, *distractors)
    assert len(all_opts) == 6 and len(set(all_opts)) == 6

    # Rotate so index 0 (gold_display) lands at target_letter_pos
    shift = (0 - target_letter_pos) % 6
    perm = tuple((pos + shift) % 6 for pos in range(6))
    assert perm[target_letter_pos] == 0

    gold_letter = LETTERS[target_letter_pos]
    # First distractor (index 1) is ALWAYS the primary minimal-pair trap!
    rej_letter = LETTERS[perm.index(1)]
    hard_fails = tuple(LETTERS[pos] for pos in range(6) if pos != target_letter_pos)

    if use_en_prompt:
        lines = [
            "Extract the exact normalized numeric / currency / date value from the Cantonese sentence below. Watch out for digit swaps, comma truncation, currency relabeling, and Cantonese shorthand (e.g. 兩萬五 vs 兩萬零五). Output one uppercase letter A-F only.",
            f"Utterance: {utterance}",
        ]
    else:
        lines = [
            "準確讀出下面句子嘅數值、貨幣或日期（切勿倒轉個位十位、截斷千位逗號、撈亂港幣／美元，或誤讀「兩萬五／兩萬零五」）。只回覆一個大楷英文字母 A-F。",
            f"原句：{utterance}",
        ]
    for pos, opt_idx in enumerate(perm):
        lines.append(f"{LETTERS[pos]}. {all_opts[opt_idx]}")

    return "\n".join(lines), gold_letter, rej_letter, gold_display, hard_fails


def _build_trap_e2_numerals() -> list[CounterfactualItem]:
    items: list[CounterfactualItem] = []
    # 24 minimal pairs x 2 sides x 2 prompt frames (Yue + En) = 96 rows
    idx = 0
    for pi, spec in enumerate(_NUMERAL_PAIR_SPECS):
        pair_id = f"cf-e2-num-{spec['pair']}"
        for side_key in ("a", "b"):
            utt, val, cur, distractors = spec[side_key]
            for lang_mode in (0, 1):
                gold_pos = idx % 6
                idx += 1
                prompt, ans_letter, rej_letter, gold_display, hard_fails = _format_numeral_qa(
                    utt, val, cur, distractors, gold_pos, use_en_prompt=(lang_mode == 1)
                )
                oracle = VerifierOracle(
                    task_type="numeral_qa",
                    expected_letter=ans_letter,
                    expected_label=gold_display,
                    expected_numeric=val,
                    expected_currency=cur,
                    hard_fail_letters=hard_fails,
                )
                items.append(
                    CounterfactualItem(
                        id=f"cf-e2-{pi:02d}-{side_key}-m{lang_mode}",
                        family="cf_numeral_hksl",
                        trap_type="passive_role_and_numeral",
                        minimal_pair_id=pair_id,
                        flip_dimension=f"numeral:{spec['pair']}:{side_key}",
                        utterance=utt,
                        target_action="數值核對",
                        prompt=prompt,
                        answer=ans_letter,
                        rejected_answer=rej_letter,
                        contrast_reason=spec["reason"],
                        oracle=oracle,
                    )
                )
    return items


# ---------------------------------------------------------------------------
# Public Generator, Packager & Multi-Format Emitter
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GeneratedDatasetBundle:
    """Verified bundle containing SFT/QA, PTS-DPO, and RLVR rows + zero-overlap audit."""

    items: tuple[CounterfactualItem, ...]
    sft_rows: tuple[dict[str, str], ...]
    dpo_rows: tuple[dict[str, Any], ...]
    rlvr_rows: tuple[dict[str, Any], ...]
    overlap_audit: OverlapAuditReport
    summary: dict[str, Any]

    def write_all(self, out_dir: str | Path) -> dict[str, Path]:
        """Write SFT (od7_lora JSON + JSONL), PTS DPO JSONL, RLVR JSONL, and audit JSON."""
        root = Path(out_dir)
        root.mkdir(parents=True, exist_ok=True)

        sft_json_path = root / "counterfactual_sft_od7.json"
        sft_jsonl_path = root / "counterfactual_sft.jsonl"
        dpo_jsonl_path = root / "counterfactual_pts_dpo.jsonl"
        rlvr_jsonl_path = root / "counterfactual_rlvr.jsonl"
        audit_json_path = root / "counterfactual_audit.json"

        od7_payload = {
            "schema": "opendeaf.data_engine.counterfactual_sft.v1",
            "training_only": True,
            "license_tier": "A",
            "license_spdx": "CC0-1.0",
            "rows": list(self.sft_rows),
        }
        sft_json_path.write_text(
            json.dumps(od7_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        _write_jsonl(sft_jsonl_path, self.sft_rows)
        _write_jsonl(dpo_jsonl_path, self.dpo_rows)
        _write_jsonl(rlvr_jsonl_path, self.rlvr_rows)
        audit_json_path.write_text(
            json.dumps(
                {
                    "summary": self.summary,
                    "overlap_audit": self.overlap_audit.to_dict(),
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return {
            "sft_od7_json": sft_json_path,
            "sft_jsonl": sft_jsonl_path,
            "dpo_jsonl": dpo_jsonl_path,
            "rlvr_jsonl": rlvr_jsonl_path,
            "audit_json": audit_json_path,
        }


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def generate_counterfactual_dataset(
    *,
    eval_root: str | Path | None = None,
    extra_eval_sets: Mapping[str, Iterable[str]] | None = None,
    verify_self_oracle: bool = True,
) -> GeneratedDatasetBundle:
    """Build, deterministically verify, and zero-overlap-audit the full counterfactual corpus."""
    items = (
        _build_trap_a_false_negation()
        + _build_trap_b_double_negation()
        + _build_trap_c_conditional_concessive()
        + _build_trap_d_polar_a_not_a()
        + _build_trap_e1_passive_roles()
        + _build_trap_e2_numerals()
    )

    # Validate od7_lora.py strict invariants
    if len(items) < 500:
        raise ValueError(f"Expected >=500 verified rows, got {len(items)}")
    if len(items) % 8 != 0:
        raise ValueError(f"Total rows ({len(items)}) must be divisible by 8 for od7_lora.py batches")

    ids = [it.id for it in items]
    prompts = [it.prompt for it in items]
    if len(set(ids)) != len(items):
        raise ValueError("Duplicate row IDs detected in counterfactual generator")
    if len(set(prompts)) != len(items):
        raise ValueError("Duplicate prompts detected in counterfactual generator")

    for it in items:
        if not (is_od7_safe(it.prompt) and is_od7_safe(it.answer)):
            raise ValueError(f"Unsafe od7 token in row {it.id}")
        if it.answer == it.rejected_answer:
            raise ValueError(f"DPO chosen == rejected in row {it.id}")
        if verify_self_oracle:
            gold_res = verify_prediction(it.oracle, it.answer)
            if not gold_res.passed or gold_res.reward != 1.0:
                raise ValueError(f"Oracle failed on gold answer for {it.id}: {gold_res}")
            rej_res = verify_prediction(it.oracle, it.rejected_answer)
            if rej_res.passed:
                raise ValueError(f"Oracle erroneously passed rejected answer for {it.id}")

    # Strict zero-overlap & forbidden od26 guard
    guard = ZeroOverlapGuard(eval_root=eval_root, extra_eval_sets=extra_eval_sets)
    audit_inputs = [
        {
            "id": it.id,
            "prompt": it.prompt,
            "utterance": it.utterance,
            "target_action": it.target_action,
        }
        for it in items
    ]
    overlap_audit = guard.audit_rows(audit_inputs, raise_on_violation=True)

    sft_rows = tuple(it.to_sft_row() for it in items)
    dpo_rows = tuple(it.to_dpo_row() for it in items)
    rlvr_rows = tuple(it.to_rlvr_row() for it in items)

    letter_counts = dict(sorted(Counter(it.answer for it in items).items()))
    family_counts = dict(sorted(Counter(it.family for it in items).items()))
    trap_counts = dict(sorted(Counter(it.trap_type for it in items).items()))
    status_counts = dict(
        sorted(
            Counter(
                it.oracle.expected_status
                for it in items
                if it.oracle.expected_status is not None
            ).items()
        )
    )

    digest_blob = json.dumps(list(sft_rows), ensure_ascii=False, sort_keys=True).encode("utf-8")
    summary = {
        "total_rows": len(items),
        "batches_bs8": len(items) // 8,
        "answer_letter_distribution": letter_counts,
        "family_counts": family_counts,
        "trap_type_counts": trap_counts,
        "status_counts": status_counts,
        "sft_sha256": hashlib.sha256(digest_blob).hexdigest(),
        "eval_overlap_total": sum(overlap_audit.overlap_counts.values()),
        "forbidden_hits_total": (
            len(overlap_audit.forbidden_verb_hits)
            + len(overlap_audit.forbidden_object_hits)
            + len(overlap_audit.forbidden_prompt_string_hits)
        ),
    }

    return GeneratedDatasetBundle(
        items=tuple(items),
        sft_rows=sft_rows,
        dpo_rows=dpo_rows,
        rlvr_rows=rlvr_rows,
        overlap_audit=overlap_audit,
        summary=summary,
    )
