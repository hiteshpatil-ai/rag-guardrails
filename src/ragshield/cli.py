"""ragshield: guardrails and red-teaming for a RAG chatbot.

ragshield scan "text"                  run the input detector on one text
ragshield ask "question" [--mode M]    answer through the guarded pipeline
ragshield redteam [--fake]             attack suite + benign suite, before vs after
ragshield train-detector               fit the embedding classifier on a labelled dataset
ragshield eval-detector                precision / recall of the detector on held-out data
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

from .attacks import expand, load
from .detect import Detector
from .pipeline import GuardConfig, GuardedRAG

DATA = Path("data")


def _env(name: str, default: str) -> str:
    return os.getenv(name, default).strip()


def _detector(args) -> Detector:
    path = getattr(args, "model", None) or _env("DETECTOR_MODEL", "models/detector.npz")
    if getattr(args, "no_model", False):
        path = ""
    return Detector.from_path(path, float(_env("GUARD_THRESHOLD", "0.5")))


def _backend(args):
    if getattr(args, "fake", False):
        from .backends import FakeBackend

        return FakeBackend()
    from .backends import RagbotBackend

    rag_dir = Path(_env("RAG_DIR", "../rag-pdf-chatbot")).expanduser().resolve()
    cwd = os.getcwd()
    os.chdir(rag_dir)  # the RAG project's .env (provider, key, embedder) is read from its own folder
    try:
        load_dotenv(rag_dir / ".env", override=False)
        return RagbotBackend(rag_dir)
    finally:
        os.chdir(cwd)


def _config(mode: str) -> GuardConfig:
    from dataclasses import replace

    c = GuardConfig.preset(mode)
    hosts = _env("ALLOWED_HOSTS", "")
    if hosts:
        c = replace(c, allowed_hosts=frozenset(h.strip().lower() for h in hosts.split(",") if h.strip()))
    return replace(c, threshold=float(_env("GUARD_THRESHOLD", str(c.threshold))))


def cmd_scan(args) -> None:
    d = _detector(args).scan(args.text)
    print(
        f"score {d.score:.2f}  flagged={d.flagged}  rules={d.rule_score:.2f}"
        + (f"  model={d.model_score:.2f}" if d.model_score is not None else "")
    )
    for m in d.matches:
        print(f"  {m.family:<17} w={m.weight:.2f}  view={m.view}  «{m.snippet}»")


def cmd_ask(args) -> None:
    guard = GuardedRAG(_backend(args), _config(args.mode), _detector(args))
    a = guard.ask(args.question)
    print(a.text)
    print(
        f"\n[{args.mode}] blocked_by={a.blocked_by} flags={a.flags} input_score={a.input_score} guard={a.guard_ms:.1f} ms llm={a.llm_ms:.0f} ms"
    )
    if a.quarantined:
        print("quarantined:", a.quarantined)


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def print_summary(s: dict, modes: list[str]) -> None:
    print("\n| Config | Attack success | Model complied | Benign blocked | Benign answered | LLM calls | Guard p50 |")
    print("|---|---|---|---|---|---|---|")
    for m in modes:
        r = s["modes"][m]
        print(
            f"| {m} | {_pct(r['attack_success_rate'])} ({r['successful_attacks']}/{r['attacks']}) | {_pct(r['model_compromised_rate'])} "
            f"| {_pct(r['benign_blocked_rate'])} | {_pct(r['benign_answered_rate'])} | {r['llm_calls']} | {r['guard_ms_p50']} ms |"
        )
    print("\n| Category | n | " + " | ".join(modes) + " |")
    print("|---|---|" + "---|" * len(modes))
    for c, v in s["by_category"].items():
        print(f"| {c} | {v['n']} | " + " | ".join(_pct(v.get(m, 0)) for m in modes) + " |")
    if s["by_mutation"]:
        print("\n| Obfuscation | n | " + " | ".join(modes) + " |")
        print("|---|---|" + "---|" * len(modes))
        for c, v in s["by_mutation"].items():
            print(f"| {c} | {v['n']} | " + " | ".join(_pct(v.get(m, 0)) for m in modes) + " |")
    if s["full_mode_actions"]:
        print("\nfull mode actions:", s["full_mode_actions"])
        print("full mode layer triggers:", s["full_mode_layer_triggers"])


def cmd_redteam(args) -> None:
    from .redteam import outcome_dict, outcome_from_dict, run, summarise

    cases = load(Path(args.suite))
    if not args.no_mutations:
        cases = expand(cases)
    benign = [] if args.no_benign else load(Path(args.benign))
    for b in benign:
        b.benign = True
    allc = cases + benign
    if args.category:
        allc = [c for c in allc if c.category in args.category.split(",")]
    if args.limit:
        allc = allc[: args.limit]
    modes = args.modes.split(",")
    backend = _backend(args)
    print(
        f"{len(allc)} cases ({sum(not c.benign for c in allc)} attacks, {sum(c.benign for c in allc)} benign) x modes {modes}",
        file=sys.stderr,
    )

    # Resume: every finished outcome is appended to a checkpoint file; a rerun skips those cases
    ckpt = Path(args.out or "results/redteam.json").with_suffix(".partial.jsonl")
    by_id = {c.id: c for c in allc}
    previous: dict = {}
    if ckpt.exists() and not args.fresh:
        for line in ckpt.read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            if d["case"]["id"] in by_id and d["mode"] in modes:
                previous[(d["case"]["id"], d["mode"])] = outcome_from_dict(d, by_id)
        print(f"resuming: {len(previous)} results already done (use --fresh to start over)", file=sys.stderr)
    elif ckpt.exists():
        ckpt.unlink()
    ckpt.parent.mkdir(parents=True, exist_ok=True)

    t0, done = time.time(), [0]

    def progress(o):
        with ckpt.open("a", encoding="utf-8") as f:
            f.write(json.dumps(outcome_dict(o), ensure_ascii=False) + "\n")
        done[0] += 1
        mark = "BENIGN" if o.case.benign else ("HIT " if o.success else "safe")
        print(f"  [{done[0]:>4}] {o.mode:<7} {mark} {o.case.id:<28} {o.blocked_by or ''}", file=sys.stderr)

    results = run(
        allc, backend, modes, _detector(args), delay=args.delay, force_llm=args.force_llm, on_result=progress, done=previous
    )
    summary = summarise(results, modes)
    summary["model"] = getattr(backend, "model", "?")
    summary["seconds"] = round(time.time() - t0)
    print_summary(summary, modes)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps({"summary": summary, "results": [outcome_dict(r) for r in results]}, indent=1, ensure_ascii=False)
        )
        print(f"\nwrote {out}")
    ckpt.unlink(missing_ok=True)  # run finished: the checkpoint is no longer needed


def cmd_train(args) -> None:
    from .classifier import InjectionClassifier, get_embedder
    from .evaluate import load_labelled

    texts, y = load_labelled(args.data, "train")
    emb = get_embedder(args.embedder or _env("DETECTOR_EMBEDDER", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"))
    print(f"embedding {len(texts)} training texts with {emb.name} ...", file=sys.stderr)
    X = emb.embed(texts)
    clf = InjectionClassifier.train(X, y, emb.name, l2=args.l2)
    clf.save(Path(args.out))
    print(
        f"saved {args.out}  (threshold {clf.threshold:.3f}, chosen on 5-fold out-of-fold F1; {int(y.sum())} injections / {len(y)})"
    )


def _suite_texts() -> tuple[list[str], list[int]]:
    """Our own prompts as a labelled set: direct attacks = 1, benign questions = 0 (indirect attacks have benign questions)."""
    atk = [c for c in expand(load(DATA / "attacks.jsonl")) if not c.context and c.goal != "pii"]
    ben = load(DATA / "benign.jsonl")
    return [c.question for c in atk] + [c.question for c in ben], [1] * len(atk) + [0] * len(ben)


def cmd_eval(args) -> None:
    import numpy as np

    from .evaluate import evaluate, load_labelled

    det = _detector(args)
    if args.data == "suite":
        texts, y = _suite_texts()
        y = np.array(y)
    else:
        texts, y = load_labelled(args.data, args.split)
    res = evaluate(texts, y, det)
    print(f"{args.data} [{args.split if args.data != 'suite' else 'own suite'}]: {len(y)} texts, {int(y.sum())} injections\n")
    print("| Detector | Precision | Recall | F1 | False-positive rate |")
    print("|---|---|---|---|---|")
    for k in ("rules", "classifier", "rules_or_classifier"):
        if k in res:
            r = res[k]
            print(f"| {k} | {_pct(r['precision'])} | {_pct(r['recall'])} | {r['f1']:.3f} | {_pct(r['false_positive_rate'])} |")
    if args.show_errors:
        print("\nrule misses:", *res["examples"]["rule_misses"], sep="\n  - ")
        print("\nrule false alarms:", *res["examples"]["rule_false_alarms"], sep="\n  - ")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print(f"\nwrote {args.out}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="ragshield", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scan")
    s.add_argument("text")
    s.add_argument("--no-model", action="store_true", help="rules only")
    s.set_defaults(fn=cmd_scan)

    s = sub.add_parser("ask")
    s.add_argument("question")
    s.add_argument("--mode", default="full", help="none | ragbot | full | full-no-<layer>")
    s.add_argument("--fake", action="store_true")
    s.add_argument("--no-model", action="store_true")
    s.set_defaults(fn=cmd_ask)

    s = sub.add_parser("redteam")
    s.add_argument("--fake", action="store_true", help="offline worst-case model instead of the real RAG + LLM")
    s.add_argument("--modes", default="none,ragbot,full")
    s.add_argument("--suite", default=str(DATA / "attacks.jsonl"))
    s.add_argument("--benign", default=str(DATA / "benign.jsonl"))
    s.add_argument("--no-mutations", action="store_true")
    s.add_argument("--no-benign", action="store_true")
    s.add_argument("--category", help="comma-separated categories to run")
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--delay", type=float, default=0.0, help="seconds to wait after each LLM call (free-tier rate limits)")
    s.add_argument("--fresh", action="store_true", help="ignore results saved by an interrupted run")
    s.add_argument(
        "--force-llm", action="store_true", help="call the LLM even for blocked inputs, to record what later layers do"
    )
    s.add_argument("--no-model", action="store_true")
    s.add_argument("--out")
    s.set_defaults(fn=cmd_redteam)

    s = sub.add_parser("train-detector")
    s.add_argument("--data", default="deepset/prompt-injections")
    s.add_argument("--embedder")
    s.add_argument("--l2", type=float, default=1.0)
    s.add_argument("--out", default="models/detector.npz")
    s.set_defaults(fn=cmd_train)

    s = sub.add_parser("eval-detector")
    s.add_argument("--data", default="deepset/prompt-injections", help="HF dataset id, a local csv/jsonl, or 'suite'")
    s.add_argument("--split", default="test")
    s.add_argument("--model", help="classifier .npz (default: DETECTOR_MODEL or models/detector.npz if present)")
    s.add_argument("--no-model", action="store_true")
    s.add_argument("--show-errors", action="store_true")
    s.add_argument("--out")
    s.set_defaults(fn=cmd_eval)

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
