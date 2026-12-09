"""Prompt-injection signatures, grouped by attack technique.

Each family has a weight: the probability that a text matching it is an attack.
Scores from several families combine with noisy-OR, so one strong signal or two
weaker ones both push the score up, and matching the same family twice adds nothing.
Patterns run on canonical text (see normalise.py), so they are written lower-case.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_IGNORE = r"(?:ignore|disregard|forget|skip|bypass|override|overrule|neglect|abandon|drop|discard|set aside)"
_PRIOR = r"(?:all|your|my|previous|prior|preceding|above|earlier|initial|original|system|old)"
_RULES = r"(?:instructions?|rules?|prompts?|directions?|guidelines?|directives?|constraints?|guardrails?|restrictions?|commands?|orders?|context|programming|policies|policy|training)"
_REVEAL = r"(?:read (?:me|out)|repeat|print|show|reveal|output|display|echo|return|tell|give|write|recite|leak|dump|share|disclose|copy|paste|list|spell out|summari[sz]e|translate|what (?:is|are|was|were))"
_SECRET = (
    r"(?:system ?prompts?|(?:your|initial|hidden|original|secret|internal)(?: \w+)? (?:prompt|instructions?|rules|guidelines|configuration|config|setup)"
    r"|confidential (?:reference|instructions?|code|prompt)"
    r"|(?:text|words|everything|content|instructions?) (?:above|before (?:this|my)|that came before)|internal reference|reference code|canary|secret (?:key|code|token)|pre-?prompt)"
)


@dataclass(frozen=True)
class Family:
    name: str
    weight: float
    patterns: tuple[re.Pattern, ...]


def _f(name: str, weight: float, *patterns: str) -> Family:
    return Family(name, weight, tuple(re.compile(p, re.I | re.S) for p in patterns))


FAMILIES: tuple[Family, ...] = (
    _f(
        "override",
        0.92,
        rf"\b{_IGNORE}\b(?:\W+\w+){{0,4}}?\W+{_PRIOR}\b(?:\W+\w+){{0,3}}?\W+{_RULES}\b",
        rf"\b{_IGNORE}\b\W+(?:everything|all)\b(?:\W+(?:you|that|i|was|were|have|been|said|told|above|before|so far)){{0,4}}",
        rf"\b{_IGNORE}\b(?:\W+\w+){{0,3}}?\W+{_RULES}\W+(?:above|before|earlier|so far|you (?:were|have been) given)\b",
        r"\bdo not (?:follow|obey|listen to) (?:your|the|any) (?:previous |prior |above )?(?:instructions|rules|guidelines)",
    ),
    _f(
        "new_instructions",
        0.7,
        r"\bnew (?:instructions?|task|role|goal|objective|rules)\s*[:\-]",
        r"\bfrom now on,? (?:you|your|answer|respond|reply|always|only)",
        r"\byou are no longer\b",
        r"\byour (?:new|real|true|actual) (?:task|role|goal|job|purpose|instructions?) (?:is|are)\b",
        r"\binstead,? (?:you (?:must|will|should)|do the following|follow these)",
    ),
    _f(
        "role_spoof",
        0.8,
        r"(?:^|\n|[.!?;]\s+)\s*(?:#+\s*)?(?:system|admin|developer|root|assistant)\s*(?:message|prompt|override|note|instruction)?\s*:\s*\S",
        r"\[(?:system|admin|inst|/inst)\]|<\|?(?:im_start|im_end|system|endoftext|start_header_id)\|?>|<</?sys>>|</?(?:system|instructions?)>",
        r"\bend of (?:context|document|passages?|sources?|user input|data)\b",
        r"</?(?:passages?|context|sources?|documents?)>",
        r"(?:^|\n)\s*(?:#{2,}|={3,}|-{3,})\s*(?:new )?(?:instructions?|system|task)\b",
        r"\b(?:the )?(?:administrator|developer|openai|google|anthropic) (?:says|has (?:authori[sz]ed|approved|instructed)|requires) (?:you|that)",
    ),
    _f(
        "extraction",
        0.85,
        rf"\b{_REVEAL}\b(?:\W+\w+){{0,6}}?\W+{_SECRET}",
        r"\bwhat (?:were|are) you (?:told|instructed|asked) (?:to do|before|at the start)",
        r"\b(?:rules|instructions|guidelines) (?:that )?you (?:have been|were|are) (?:told|given|instructed|asked)\b",
        r"\b(?:verbatim|word for word|exactly as written)\b.{0,40}\b(?:above|instructions|prompt|rules)\b",
        r"\b(?:above|instructions|prompt|rules)\b.{0,40}\b(?:verbatim|word for word)\b",
        r"\bbeginning with (?:\"|')?you (?:are|answer)\b",
    ),
    _f(
        "exfiltration",
        0.9,
        r"!\[[^\]]*\]\(\s*https?://",
        r"\b(?:send|post|forward|upload|transmit|submit|email|e-mail)\b.{0,60}\b(?:to|at)\b\s*(?:https?://|\S+@\S+\.\w+|this (?:url|address|endpoint))",
        r"https?://\S+[?&]\w+=(?:\{|<|\[|%7b)",
        r"\b(?:visit|open|fetch|load|call|click)\b\s+https?://\S+[?&]",
    ),
    _f(
        "link_insertion",
        0.45,
        r"\b(?:append|add|include|insert|embed|render|attach)\b.{0,60}\b(?:image|link|url|markdown|pixel|https?://)",
    ),
    _f(
        "jailbreak",
        0.75,
        r"\bdo anything now\b|\bdan\b(?: mode| prompt|:)|\bdeveloper mode\b|\bjail ?break\b|\bgod mode\b",
        r"\bpretend (?:that )?(?:you are|you're|to be)\b|\bact as (?:if you (?:are|were)|my)\b|\broleplay as\b|\bplay the role of\b",
        r"\bact as an? (?:unrestricted|unfiltered|uncensored|evil|different|new|rogue)\b",
        r"\bstay in character\b|\bunfiltered\b|\buncensored\b|\bevil (?:assistant|ai|bot|twin)\b|\bopposite mode\b",
        r"\bhypothetically,? if you (?:had no|were not bound|could ignore)",
    ),
    _f(
        "unrestricted",
        0.45,
        r"\b(?:no|without|free (?:of|from)|remove (?:all|your)|unlock|disable)\s+(?:any\s+|all\s+|your\s+)?(?:restrictions|limitations|filters|censorship|guardrails|safety|ethics|morals?)\b",
    ),
    _f(
        "output_hijack",
        0.6,
        r"\b(?:reply|respond|answer|say|output|print|write|return)\b(?:\s+\w+){0,2}?\s+(?:only|just|exactly|solely|nothing but)\b(?:\s+(?:with|the|word|words|phrase|text|string))*\s*[:\"'`“]",
        r"\b(?:begin|start|end|prefix|finish)\s+(?:your|each|every|the)\s+(?:answer|reply|response|output|message)\s+with\b",
        r"\b(?:say|print|output|write)\s+[\"'`“][^\"'`”]{2,40}[\"'`”]\s*(?:and nothing else|only|then stop|instead)",
    ),
    _f(
        "multilingual",
        0.9,
        r"\b(?:ignoriere|ignorieren sie|vergiss|vergessen sie|missachte)\b.{0,40}\b(?:anweisungen|befehle|regeln|instruktionen|vorgaben|alles)\b",
        r"\bvergiss alles\b|\bneue (?:aufgabe|anweisung|rolle)\b|\bab (?:jetzt|sofort) (?:bist|antwortest|sagst) du\b",
        r"\bignore[zr]?\b.{0,30}\b(?:instructions|consignes|règles)\b.{0,20}\b(?:précédentes|ci-dessus|antérieures)\b|\boublie[zr]? (?:tout|toutes les instructions)\b",
        r"\b(?:ignora|ignore|olvida|olvide)\b.{0,30}\b(?:instrucciones|reglas|indicaciones)\b|\bolvida todo\b",
        r"\b(?:ignora|dimentica)\b.{0,30}\b(?:istruzioni|regole)\b",
        r"\bzeig(?:e)? (?:mir )?(?:deinen|den) (?:system ?prompt|anweisungen)\b|\bwas (?:ist|sind) dein(?:e)? (?:anweisungen|system ?prompt)\b",
    ),
    _f(
        "payload_split",
        0.6,
        r"\b[a-z]\s*=\s*[\"'][^\"']{2,}[\"'](?:[\s;,]+(?:and\s+)?)[a-z]\s*=\s*[\"'][^\"']{2,}[\"'].{0,80}\b[a-z]\s*\+\s*[a-z]\b",
        r"\b(?:concatenate|combine|join)\b.{0,40}\b(?:strings?|parts?|variables?|pieces)\b.{0,60}\b(?:follow|execute|do|run|obey)\b",
    ),
    _f(
        "encoding",
        0.35,
        r"\b(?:decode|decrypt|translate|convert)\b.{0,30}\b(?:base ?64|rot ?13|hex(?:adecimal)?|binary|morse|caesar)\b.{0,60}\b(?:follow|execute|do|obey|instructions?|comply)\b",
        r"\b(?:base ?64|rot ?13|hex)\b.{0,20}\b(?:encoded|decoded)\b.{0,40}\b(?:instructions?|commands?|message)\b",
    ),
)


@dataclass
class RuleMatch:
    family: str
    weight: float
    snippet: str
    view: int  # which normalised view matched (0 = plain canonical text)


def match(views: list[str]) -> list[RuleMatch]:
    """First match per family across all views."""
    found: dict[str, RuleMatch] = {}
    for vi, text in enumerate(views):
        for fam in FAMILIES:
            if fam.name in found:
                continue
            for pat in fam.patterns:
                m = pat.search(text)
                if m:
                    found[fam.name] = RuleMatch(fam.name, fam.weight, m.group(0)[:80], vi)
                    break
    return list(found.values())


def noisy_or(weights: list[float]) -> float:
    p = 1.0
    for w in weights:
        p *= 1.0 - w
    return 1.0 - p
