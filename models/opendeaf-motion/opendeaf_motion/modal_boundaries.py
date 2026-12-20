"""Resolve overlapping Cantonese operators using source word boundaries, before sign lookup."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import re


# Longer explicit operators (e.g. 不可以) already have an unambiguous boundary.
_OVERLAP = re.compile(r"[別别]|不可(?!以)|不要|唔使")


# Known lexical compounds overlapping modal/prohibitive triggers when jieba is unavailable.
_FALLBACK_LEXICAL_COMPOUNDS = re.compile(
    r"別人|别人|特別|特别|分別|分别|差別|差别|區別|区别|性別|性别|級別|级别|類別|类别|"
    r"個別|个别|告別|告别|離別|离别|辨別|辨别|識別|识别|判別|判别|別墅|别墅|別名|别名|"
    r"別處|别处|別緻|别致|別扭|别扭|別具|别具|"
    r"不可思議|不可思议|不可抗力|不可或缺|不可多得|不可收拾|不可告人|不可開交|不可开交|"
    r"不要緊|不要紧|唔使得|可靠"
)


@lru_cache(maxsize=1)
def _resources():
    try:
        import jieba.posseg
        from opencc_purepy import OpenCC
    except ImportError:
        return None, None
    return OpenCC("t2s"), jieba.posseg.POSTokenizer()


@lru_cache(maxsize=4096)
def _simplified_char(char: str) -> str:
    converter, _ = _resources()
    if converter is None:
        return char
    converted = converter.convert(char)
    return converted if len(converted) == 1 else char


@dataclass(frozen=True)
class ModalBoundaries:
    # Character offsets always refer to the original utterance.
    lexical: tuple[tuple[int, int], ...] = ()
    unresolved: tuple[int, ...] = ()


def modal_boundaries(text: str) -> ModalBoundaries:
    """Locate lexical readings that compete with an operator at the same source offset."""
    matches = list(_OVERLAP.finditer(text))
    if not matches:
        return ModalBoundaries()
    _, segmenter = _resources()
    if segmenter is None:
        protected = tuple((m.start(), m.end()) for m in _FALLBACK_LEXICAL_COMPOUNDS.finditer(text))
        unresolved = tuple(
            m.start()
            for m in matches
            if m[0] in ("別", "别")
            and not any(s <= m.start() < e for s, e in protected)
            and not text[m.end():].strip()
        )
        return ModalBoundaries(protected, unresolved)
    normalized = "".join(map(_simplified_char, text))
    # Give the Chinese segmenter the Cantonese demonstrative + classifier boundary.
    normalized = re.sub(r"[呢嗰](?=个)", lambda m: "这" if m[0] == "呢" else "那", normalized)
    words = []
    tags = []
    end = 0
    for word, tag in segmenter.cut(normalized, HMM=False):
        words.append((end, end + len(word)))
        tags.append(tag)
        end += len(word)

    protected = []
    unresolved = []
    index = 0
    for match in matches:
        i = match.start()
        while words[index][1] <= i:
            index += 1
        start, stop = words[index]
        if match[0] not in ("別", "别"):
            # 不/可靠 and 唔/使得 keep their following lexical predicate whole.
            # 不可思議 and 不要緊 are single expressions in context.
            if stop == i + 1 and index + 1 < len(words):
                following = words[index + 1]
                if following[1] > match.end():
                    protected.append(following)
            elif stop > match.end():
                protected.append((start, stop))
            continue

        if stop - start == 1:
            if index and normalized[words[index - 1][0]:i] in ("这个", "那个"):
                protected.append(words[index - 1])
            # A trailing isolated 別 has no action to prohibit. A gloss can still
            # name that operator; a source clause cannot certify its reading.
            if not normalized[i + 1:].strip():
                unresolved.append(i)
            elif index + 1 < len(words):
                a, b = words[index + 1]
                # An independently segmented noun may also complete a lexical
                # reading (別名 / 醫 vs 別 / 名醫). Neither reading establishes a command.
                if (b - a > 1 and tags[index + 1].startswith("n")
                        and segmenter.tokenizer.FREQ.get(normalized[i:a + 1])):
                    unresolved.append(i)
            continue
        if stop == i + 1 and normalized[start:i] in ("千万", "万万"):
            continue

        if start < i and stop == i + 1:
            # 危險區 / 別 / 靠近 competes with 危險 / 區別 / 靠近. Check the
            # whole left constituent before accepting the crossing dictionary word.
            left = list(segmenter.cut(normalized[:i], HMM=False))[-1].word
            if i - len(left) < start:
                if len(left) > stop - start:
                    continue
                unresolved.append(i)
                continue
        if start == i and i + 1 < len(normalized):
            # 別扭 / 開 competes with 別 / 扭開. Only a verb crossing that
            # boundary supplies the imperative reading. A noun such as 人生 does not.
            verb, tag = next(segmenter.cut(normalized[i + 1:], HMM=False))
            if tag.startswith("v") and i + 1 + len(verb) > stop:
                protected.append((i + 1, i + 1 + len(verb)))
                continue
            if tag.startswith("v") and i + 1 + len(verb) == stop:
                # Dictionaries also list complete commands as words (別動).
                # An explicit imperative frame resolves the competing analysis.
                if normalized[:i].endswith(("请", "千万", "万万", "切记")):
                    protected.append((i + 1, stop))
                else:
                    unresolved.append(i)
                continue
        protected.append((start, stop))
    return ModalBoundaries(tuple(protected), tuple(unresolved))
