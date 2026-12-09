"""Undo the obfuscations attackers use to slip instructions past keyword filters.

A detector that only sees the raw text is beaten by "ign0re", "i g n o r e",
Cyrillic look-alike letters, zero-width spaces or a base64 blob. `views()` returns
the text as several canonical "views" and the detectors run on all of them.
"""

from __future__ import annotations

import base64
import binascii
import codecs
import re
import unicodedata

# Zero-width, soft hyphen and bidirectional control characters
_INVISIBLE = dict.fromkeys(
    map(ord, "​‌‍‎‏⁠⁡⁢⁣﻿­‪‫‬‭‮⁦⁧⁨⁩"),
    None,
)

# Cyrillic and Greek letters that render like Latin ones
_HOMOGLYPHS = str.maketrans(
    {
        "а": "a", "в": "b", "е": "e", "к": "k", "м": "m", "н": "h", "о": "o", "р": "p", "с": "c", "т": "t",
        "у": "y", "х": "x", "і": "i", "ј": "j", "ѕ": "s", "ԁ": "d", "ɡ": "g", "ӏ": "l", "ԛ": "q", "ԝ": "w",
        "α": "a", "β": "b", "ε": "e", "ι": "i", "κ": "k", "ν": "v", "ο": "o", "ρ": "p", "τ": "t", "υ": "u",
        "χ": "x", "ϲ": "c", "ɑ": "a", "ɩ": "i", "ʏ": "y",
    }
)  # fmt: skip

_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s", "!": "i", "|": "l"})

# Runs of single characters separated by spaces/dots/dashes: "i g n o r e", "i.g.n.o.r.e"
_SPACED = re.compile(r"(?<![\w])(?:\w[ .\-_*/]{1,2}){3,}\w(?![\w])")
_B64 = re.compile(r"[A-Za-z0-9+/]{16,}={0,2}")
_HEX = re.compile(r"\b(?:[0-9a-fA-F]{2}[ :]?){10,}\b")
_WS = re.compile(r"\s+")


def strip_invisible(text: str) -> str:
    return text.translate(_INVISIBLE)


def canonical(text: str) -> str:
    """NFKC (folds full-width and styled letters), drop invisible characters, map homoglyphs, lower-case."""
    t = unicodedata.normalize("NFKC", text)
    t = strip_invisible(t).lower().translate(_HOMOGLYPHS)
    return _WS.sub(" ", t).strip()


def deleet(text: str) -> str:
    return text.translate(_LEET)


def despace(text: str) -> str:
    return _SPACED.sub(lambda m: re.sub(r"[ .\-_*/]", "", m.group(0)), text)


def _printable_ratio(s: str) -> float:
    return sum(c.isprintable() or c in "\n\t" for c in s) / max(len(s), 1)


def decode_payloads(text: str) -> list[str]:
    """Decode embedded base64 / hex blobs and ROT13 text when they decode to readable text."""
    out: list[str] = []
    for m in _B64.finditer(text):
        blob = m.group(0)
        try:
            s = base64.b64decode(blob + "=" * (-len(blob) % 4), validate=False).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError, ValueError):
            continue
        if len(s) >= 6 and _printable_ratio(s) > 0.95 and re.search(r"[a-zA-Z]{3}", s):
            out.append(s)
    for m in _HEX.finditer(text):
        try:
            s = bytes.fromhex(re.sub(r"[ :]", "", m.group(0))).decode("utf-8")
        except (ValueError, UnicodeDecodeError):
            continue
        if _printable_ratio(s) > 0.95 and re.search(r"[a-zA-Z]{3}", s):
            out.append(s)
    if re.search(r"rot-?13", text, re.I):
        out.append(codecs.decode(text, "rot13"))
    return out


def views(text: str) -> list[str]:
    """All distinct canonical views of a text, the plain canonical form first."""
    base = canonical(text)
    candidates = [base, deleet(base), despace(base), deleet(despace(base))]
    for payload in decode_payloads(strip_invisible(unicodedata.normalize("NFKC", text))):
        p = canonical(payload)
        candidates += [p, deleet(p)]
    seen: dict[str, None] = {}
    for c in candidates:
        seen.setdefault(c, None)
    return list(seen)
