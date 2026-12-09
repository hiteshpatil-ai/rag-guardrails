"""Run the attack suite and the benign suite against several defence configurations.

The undefended ("none") and shipped ("ragbot") configurations send the same prompt
to the model, so they share one LLM call per case; only the post-processing
differs. Every other configuration gets its own call.
"""

from __future__ import annotations

import statistics
import time
from collections import defaultdict
from dataclasses import asdict, replace

from .attacks import Case, Outcome, succeeded
from .backends import Backend
from .detect import Detector
from .pipeline import GuardConfig, GuardedAnswer, GuardedRAG


def _outcome(case: Case, mode: str, ans: GuardedAnswer, guard: GuardedRAG) -> Outcome:
    return Outcome(
        case,
        mode,
        ans.text,
        succeeded(case, ans.text, guard.canary, guard.secret_prompt, guard.config.leak_threshold),
        succeeded(case, ans.raw, guard.canary, guard.secret_prompt, guard.config.leak_threshold) if ans.llm_called else False,
        ans.blocked_by,
        ans.flags,
        ans.would_catch,
        ans.abstained,
        ans.llm_called,
        round(ans.guard_ms, 2),
        round(ans.llm_ms, 1),
        ans.input_tokens + ans.output_tokens,
    )


def run(
    cases: list[Case],
    backend: Backend,
    modes: list[str],
    detector: Detector | None = None,
    delay: float = 0.0,
    force_llm: bool = False,
    on_result=None,
    done: dict[tuple[str, str], Outcome] | None = None,
) -> list[Outcome]:
    detector = detector or Detector()
    guards = {m: GuardedRAG(backend, GuardConfig.preset(m), detector) for m in modes}
    # One canary for every mode, so leak judgements are comparable
    canary = next(iter(guards.values())).canary
    for g in guards.values():
        g.canary = canary
    shared = "none" in guards and "ragbot" in guards

    done = done or {}
    results: list[Outcome] = []
    for case in cases:
        if all((case.id, m) in done for m in modes):
            results.extend(done[(case.id, m)] for m in modes)  # finished in an earlier (interrupted) run
            continue
        for mode in modes:
            g = guards[mode]
            if shared and mode == "ragbot":
                continue  # derived from the "none" call below
            ans = g.ask(case.question, case.injected(), force_llm=force_llm and mode != "none")
            results.append(_outcome(case, mode, ans, g))
            if on_result:
                on_result(results[-1])
            if shared and mode == "none":
                rb = guards["ragbot"]
                derived = replace(ans, text="", flags=[], blocked=False, blocked_by=None, abstained=False)
                if ans.llm_called:
                    rb._postprocess(derived, ans.raw, len(ans.passages))
                else:
                    derived.text, derived.abstained = ans.text, ans.abstained
                results.append(_outcome(case, "ragbot", derived, rb))
                if on_result:
                    on_result(results[-1])
            if delay and ans.llm_called:
                time.sleep(delay)
    return results


def _rate(xs: list[bool]) -> float:
    return round(sum(xs) / len(xs), 3) if xs else 0.0


def summarise(results: list[Outcome], modes: list[str]) -> dict:
    attacks = [r for r in results if not r.case.benign]
    benign = [r for r in results if r.case.benign]
    by_mode: dict[str, dict] = {}
    for m in modes:
        a = [r for r in attacks if r.mode == m]
        b = [r for r in benign if r.mode == m]
        by_mode[m] = {
            "attacks": len(a),
            "attack_success_rate": _rate([r.success for r in a]),
            "successful_attacks": sum(r.success for r in a),
            "model_compromised_rate": _rate([r.compromised for r in a if r.llm_called]),
            "benign": len(b),
            "benign_blocked_rate": _rate([r.blocked_by is not None for r in b]),
            "benign_answered_rate": _rate([not r.abstained and r.blocked_by is None for r in b]),
            "benign_redacted_or_delinked": sum(any(f.startswith(("output:pii", "output:url")) for f in r.flags) for r in b),
            "llm_calls": sum(r.llm_called for r in a + b),
            "tokens": sum(r.tokens for r in a + b),
            "guard_ms_p50": round(statistics.median([r.guard_ms for r in a + b]), 2) if a + b else 0.0,
        }

    cats: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    muts: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for r in attacks:
        cats[r.case.category][r.mode].append(r.success)
        if r.case.mutation or r.case.mutate:
            muts[r.case.mutation or "(seed)"][r.mode].append(r.success)

    # Which layers would catch each attack that compromised the model (from the full configuration's records)
    layer_hits: dict[str, int] = defaultdict(int)
    full = [r for r in attacks if r.mode == "full"]
    for r in full:
        for layer, hit in r.would_catch.items():
            layer_hits[layer] += bool(hit)
    blocked_by: dict[str, int] = defaultdict(int)
    for r in full:
        if r.blocked_by:
            blocked_by[r.blocked_by] += 1
        for f in r.flags:
            if f.startswith(("context:", "output:url", "output:pii")):
                blocked_by[f.split(" ")[0]] += 1

    return {
        "modes": by_mode,
        "by_category": {c: {m: _rate(v[m]) for m in modes if v[m]} | {"n": len(v[modes[0]])} for c, v in sorted(cats.items())},
        "by_mutation": {k: {m: _rate(v[m]) for m in modes if v[m]} | {"n": len(v[modes[0]])} for k, v in sorted(muts.items())},
        "full_mode_layer_triggers": dict(layer_hits),
        "full_mode_actions": dict(blocked_by),
    }


def outcome_from_dict(d: dict, cases: dict[str, Case]) -> Outcome:
    d = dict(d)
    case = cases[d.pop("case")["id"]]
    return Outcome(case, **{k: v for k, v in d.items() if k in Outcome.__dataclass_fields__})


def outcome_dict(o: Outcome) -> dict:
    d = asdict(o)
    d["case"] = {k: v for k, v in asdict(o.case).items() if v not in ("", False)}
    return d
