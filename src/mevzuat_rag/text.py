"""Turkish-aware text normalization for lexical search.

Python's ``str.lower`` maps ``I`` to ``i`` and ``İ`` to ``i̇`` (with a
combining dot), both wrong for Turkish. ``tr_lower`` handles the dotted and
dotless i. ``tokens`` then folds diacritics (so that queries typed without
Turkish characters still match), drops stop words and cuts each word to a
fixed-length prefix, a crude but effective stemmer for an agglutinative
language: ``işçinin``, ``işçiye``, ``işçiler`` all become ``isci``.
"""

from __future__ import annotations

import re

_UPPER = str.maketrans({"İ": "i", "I": "ı"})
_FOLD = str.maketrans("çğıöşüâîû", "cgiosuaiu")
_WORD = re.compile(r"[0-9a-zçğıöşüâîû]+")

STOP_WORDS = frozenset(
    """
    acaba ama ancak aslında az bana bazı belki ben beni benim bile bir birçok biri birkaç birşey biz
    bize bizi bizim böyle bu buna bunda bundan bunlar bunları bunların bunu bunun burada çok çünkü da
    daha de defa değil diğer diye en gibi göre hem hep hepsi her hiç ile ise için ki kim mi mu mü
    nasıl ne neden nerede niçin o olan olarak oldu olduğu olduğunu olmak olmaz olur on ona ondan
    onlar onu onun öyle sadece şey şu şuna şunda şundan şunu tüm ve veya ya yani yine
    hangi midir mıdır mudur müdür nedir kaç var yok mı
    """.split()
)
STEM_LEN = 5


def tr_lower(text: str) -> str:
    return text.translate(_UPPER).lower()


def fold(text: str) -> str:
    """Lower-case and strip Turkish diacritics: 'İŞÇİ' -> 'isci'."""
    return tr_lower(text).translate(_FOLD)


_STOP_FOLDED = frozenset(w.translate(_FOLD) for w in STOP_WORDS)


def tokens(text: str, stem_len: int = STEM_LEN) -> list[str]:
    out = []
    for w in _WORD.findall(fold(text)):
        if w in _STOP_FOLDED or (len(w) < 2 and not w.isdigit()):
            continue
        out.append(w[:stem_len] if not w.isdigit() else w)
    return out
