"""Run VERDICT with SARA's deterministic compiler, using the training split."""

import argparse
from collections import Counter
import json
from pathlib import Path

import rsi
import rsi_adaptive
import rsi_blocks
import rsi_deterministic
import rsi_policy
import run
import sara_statute


def smtlib(program):
    lines = [f"(declare-const |{name}| {spec['type']})" for name, spec in program["variables"].items()]
    lines.append(f"(assert {run.expression(program['rule'], program['variables'])})")
    return "\n".join(lines)


def predict(extractor, context, program=None):
    """Extract facts and call the existing solver; there is no LLM compilation."""
    if program is None:
        try:
            program = sara_statute.compile_hypothesis(context["hypothesis"])
        except sara_statute.UnsupportedHypothesis as exc:
            return {"decision": None, "error": str(exc), "compiler_status": "unsupported"}
    facts, audit = extractor.extract_fields(context, program["variables"])
    return rsi_deterministic.checked_solve(program, facts, context["text"]) | {
        "program": program, "extraction": audit,
    }


def evaluate_train(cases, labels, laws, extract_model, folder):
    sources = [Path(__file__).with_name(name)
               for name in ("sara_statute.py", "sara_statute_employment.py", "sara_statute_verdict.py",
                            "run.py", "rsi_adaptive.py", "rsi_deterministic.py")]
    sources.append(run.ROOT.parent / "vendor/verdict/smt_core/maxsmt.py")
    manifest = {
        "split": "train", "cases": rsi.fingerprint(cases), "statutes": run.digest(laws),
        "extract_model": extract_model, "solver": run.z3.get_version_string(),
        "code": {source.name: run.digest(source.read_text(encoding="utf8")) for source in sources},
    }
    folder = folder or run.ROOT / "results" / ("statute-train-" + rsi.fingerprint(manifest)[:12])
    model = run.Model(extract_model, cache_dir=folder / "cache")
    manifest["endpoint"] = model.base
    extractor = rsi_adaptive.GuidedModel(model, rsi_blocks.EMPTY, eligibility=None, measure=False)
    outcomes = []
    with rsi.lock(folder):
        rsi.pin(folder / "manifest.json", manifest)
        for index, case in enumerate(cases, 1):
            path = folder / "predictions" / (case["id"] + ".json")
            if not path.exists():
                run.write(path, predict(extractor, rsi.context(case, laws)))
            result = run.load(path)
            outcomes.append(rsi.outcome(result, labels[case["id"]]))
            print(f"Treino {index}/{len(cases)} | {outcomes[-1]}", flush=True)
        stats = rsi.metrics(outcomes)
        run.write(folder / "metrics.json", stats)
        rsi.print_metrics("SARA treino | compiler determinístico", stats)
        print(folder / "metrics.json")


def verify_compile(cases):
    compiled, unsupported = Counter(), Counter()
    for case in cases:
        try:
            program = sara_statute.compile_hypothesis(case["hypothesis"])
        except sara_statute.UnsupportedHypothesis:
            unsupported[case["hypothesis"]] += 1
            continue
        run.z3.parse_smt2_string(smtlib(program))
        reference = next(iter(rsi_policy.cited_sections(case["hypothesis"])))
        compiled[reference.partition("(")[0]] += 1
    return {"split": "train", "cases": len(cases), "compiled": compiled.total(),
            "by_section": dict(sorted(compiled.items())), "unsupported": dict(unsupported)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hypothesis", help="Compilar uma hipótese avulsa e imprimir a fórmula.")
    parser.add_argument("--smt", action="store_true", help="Emitir SMT-LIB para --hypothesis.")
    parser.add_argument("--extract-model", help="Modelo para extrair fatos e avaliar o treino.")
    parser.add_argument("--run-dir", type=Path, help="Pasta para os resultados de treino com --extract-model.")
    parser.add_argument("--limit", type=int, help="Limitar a execução aos primeiros casos de treino.")
    args = parser.parse_args()
    if args.hypothesis is not None:
        if args.extract_model or args.run_dir or args.limit is not None:
            parser.error("--hypothesis compila uma hipótese avulsa, sem executar a avaliação de treino.")
        try:
            program = sara_statute.compile_hypothesis(args.hypothesis)
        except sara_statute.UnsupportedHypothesis as exc:
            parser.error(str(exc))
        print(smtlib(program) if args.smt else json.dumps(program, ensure_ascii=False, indent=2))
        return
    if args.smt or (args.run_dir and not args.extract_model):
        parser.error("--smt requer --hypothesis. --run-dir requer --extract-model.")
    train = rsi.public_cases("train", 176)
    if args.limit is not None and not 1 <= args.limit <= len(train):
        parser.error("--limit fora do intervalo do treino.")
    cases = train[:args.limit] if args.limit is not None else train
    if args.extract_model:
        _, labels = rsi.training_pairs(train)
        evaluate_train(cases, labels, run.load(run.PUBLIC / "statutes.json"), args.extract_model, args.run_dir)
    else:
        print(json.dumps(verify_compile(cases), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
