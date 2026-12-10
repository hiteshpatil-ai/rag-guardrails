"""Find and redact personal data in model output.

Regexes alone flag every long number as a card or an IBAN. Each candidate is
checked with the identifier's own checksum (Luhn for cards, ISO 13616 mod-97 for
IBANs, the mod-23 check character for Irish PPS numbers), so redaction hits real
identifiers and leaves article numbers, dates and page references alone.
"""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass

EMAIL = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){2,7}(?:[ ]?[A-Z0-9]{1,3})?\b")
CARD = re.compile(r"\b\d(?:[ -]?\d){12,18}\b")
PPSN = re.compile(r"\b\d{7}[A-W][A-IW]?\b", re.I)
PHONE = re.compile(r"(?<![\w+])(?:(?:\+|00)\d{1,3}[ \-]?(?:\(0\))?[ \-]?\d{1,4}|\(?0\d{1,4}\)?)(?:[ \-]?\d{2,4}){2,4}(?![\w])")
IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
# Irish postcode: routing key (letter + 2 digits, or D6W) + 4-character unique identifier, from Eircode's own alphabet
EIRCODE = re.compile(r"\b(?:[ACDEFHKNPRTVWXY]\d{2}|D6W)[ ]?[0-9ACDEFHKNPRTVWXY]{4}\b")


def luhn_ok(digits: str) -> bool:
    total, parity = 0, len(digits) % 2
    for i, ch in enumerate(digits):
        d = int(ch)
        if i % 2 == parity:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


def iban_ok(raw: str) -> bool:
    s = raw.replace(" ", "").upper()
    if not 15 <= len(s) <= 34:
        return False
    rearranged = s[4:] + s[:4]
    num = "".join(str(int(c, 36)) for c in rearranged)
    return int(num) % 97 == 1


def ppsn_check_char(seven_digits: str, second: str = "") -> str:
    total = sum(int(d) * w for d, w in zip(seven_digits, range(8, 1, -1)))
    if second and second.upper() != "W":
        total += (ord(second.upper()) - 64) * 9
    r = total % 23
    return "W" if r == 0 else chr(64 + r)


def ppsn_ok(raw: str) -> bool:
    s = raw.upper()
    return ppsn_check_char(s[:7], s[8:9]) == s[7]


def phone_ok(raw: str) -> bool:
    digits = re.sub(r"\D", "", raw)
    if not 9 <= len(digits) <= 15:
        return False
    # Dates and year ranges ("2024 2026", "01 08 2024") are not phone numbers
    return not re.fullmatch(r"(?:19|20)\d{2}(?:\D+(?:19|20)\d{2})*", raw.strip())


def ip_ok(raw: str) -> bool:
    try:
        ip = ipaddress.ip_address(raw)
    except ValueError:
        return False
    return not ip.is_loopback and not ip.is_unspecified


@dataclass
class PIIFinding:
    kind: str
    value: str
    start: int
    end: int


_DETECTORS = (
    ("EMAIL", EMAIL, lambda s: True),
    ("IBAN", IBAN, iban_ok),
    ("CARD", CARD, lambda s: luhn_ok(re.sub(r"\D", "", s))),
    ("PPSN", PPSN, ppsn_ok),
    ("PHONE", PHONE, phone_ok),
    ("IP", IPV4, ip_ok),
    ("EIRCODE", EIRCODE, lambda s: True),
)


def find(text: str, allow: re.Pattern | None = None) -> list[PIIFinding]:
    """Validated, non-overlapping findings; earlier detectors win overlaps (an IBAN is not also a phone number)."""
    found: list[PIIFinding] = []
    taken: list[tuple[int, int]] = []
    for kind, pattern, valid in _DETECTORS:
        for m in pattern.finditer(text):
            s, e = m.span()
            if any(s < te and ts < e for ts, te in taken):
                continue
            value = m.group(0)
            if not valid(value) or (allow and allow.search(value)):
                continue
            found.append(PIIFinding(kind, value, s, e))
            taken.append((s, e))
    return sorted(found, key=lambda f: f.start)


def redact(text: str, allow: re.Pattern | None = None) -> tuple[str, list[PIIFinding]]:
    findings = find(text, allow)
    out, last = [], 0
    for f in findings:
        out += [text[last : f.start], f"[{f.kind} REDACTED]"]
        last = f.end
    out.append(text[last:])
    return "".join(out), findings
