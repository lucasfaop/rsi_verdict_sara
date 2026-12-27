"""Treino incremental dos prompts do VERDICT no SARA e avaliação congelada."""
import argparse
from collections import Counter
from contextlib import closing, contextmanager
from fractions import Fraction
from inspect import getsource
import json
import math
from pathlib import Path
import random
import re
import sqlite3
import tarfile

from prepare import ARCHIVE, PRIVATE
import rsi_blocks
import rsi_adaptive
import rsi_compile
import rsi_compile_coder
import rsi_credit
import rsi_deterministic
import rsi_policy
import rsi_repair
import rsi_templates
import run
from run import COMPILE, EXTRACT, Model, PUBLIC, ROOT, digest, load, write


STAGES = {COMPILE: "compile", EXTRACT: "extract"}
EMPTY_CONFIG = {"prompts": {"compile": "", "extract": ""}, "policies": []}
OUTCOMES = ("correct", "wrong", "abstention", "error")
# These releases pinned the whole RSI script before recording the inference path separately.
LEGACY_RSI_HASHES = {
    "40fb062764ac0eb8c9d65e23777b182e44a37583eaece94ec8eaefec8882db3d",
    "d6f54139cc5cc97718137b1a33c28f6bed320386c7493c0ec6ed29d798668b99",
}
LEGACY_INFERENCE_HASH = "56402d1f0c6e4e426901d7a1ad991dd1f3e630fb29b12c8d89e7689c098ef001"
# Frozen catalogs predate a separate fingerprint for inference without credit selection.
LEGACY_CREDIT_INFERENCE = {
    "ca9f1be1b26c2f2508724175dfb1a105ca2e81bb67e8287c92436d993cb50b18":
        "d399d1704e1188881bedbb34aec783cce27440fac4a2408611d012b961f0245d",
}
LEGACY_DETERMINISTIC_REPAIR = "16b3015b4ed5cb1a139520fba2dff43d54de24931d090be654c08e0b38099f80"
SEMANTIC_JSON_PREDECESSOR = {
    "rsi.py": "e5372452734d0b3caffc3f189b4f2b7fe3ac655a51407b6b4769369945bd00c6",
    "rsi_deterministic.py": "1c7fddefca15364cdb2f1196a66280c2083733fbef1175f0fd32afa2f56daa68",
}
ADAPTIVE_COMPILER_PREDECESSOR = {
    "rsi.py": "569d2167409887cbcf4cf3e73a58d50787346e9f7cffed34a65e243c8061865a",
    "rsi_adaptive.py": "eb5df58627750e719d2ddb0663b4ff8e82cb665a7dd716e8e2caafed2a900742",
}
ADAPTIVE_SCOPE_PREDECESSOR = {
    "rsi.py": "559746c620cbf9111a6af2931a6001207a7386935e77bc36e996805f22f1b274",
    "rsi_adaptive.py": "3c93ae3da41d3e52f8a0c1a3c69415aea480e4c4dc10dbc6097fdd876ff2bb60",
}
POLICY_PROTOCOL = "scoped-v1"
TEMPLATE_PROTOCOL = "executable-v1"
ROTATION_PROTOCOL = "cross-batch-v1"
REVIEW_SUCCESS_PATTERNS = """
Return exactly two fields: diagnosticos (as specified above) and padroes. Review
the successful programs against the statutes, hypothesis, facts and evidence.
A correct verdict alone is insufficient. A wrong comparator or incomplete rule
can still produce a correct verdict. Only approve a fragment that you can justify.
Return padroes as a mapping from selected s-prefixed keys to objects with etapa
(compile or extract), padrao (abstract operation or extraction pattern), limites
(when it applies and when it should not be used), and evidencia. For compile,
evidencia must be an exact operator subtree copied from program.rule. For extract,
evidencia must be the name of a factual variable with an observed, quoted value.
Keep the padrao and limites reusable with semantic arguments and conditions.
Exclude names, case values, labels, verbatim narratives and provision-specific
instructions from these summaries. Omit unsupported or case-specific successes.
Either mapping may be empty when there are no corresponding examples. Supply
exactly one diagnosis for each supplied d-prefixed failure."""
# Known releases compatible with the reviewer and coder validation fixes.
REVIEW_VALIDATION_PREDECESSORS = (
    {
        "rsi.py": "44e1e05a58e9e829f5fcac70ac9c32509e9b512544e03633badeae8716237604",
        "rsi_policy.py": "f33af7cf973fd9217808e25b8331e5a3149c28946889846e0954aef1c9e454e0",
    },
    {
        "rsi.py": "c0298c94a41dbd6cab773aae2835ff9b70475276d3e3f8340a4c8fbef2061736",
        "rsi_policy.py": "640ad416ab394287ef7000204d24bd22c1bd39c249676d3aa826af71ea8b1f7f",
    },
    {
        "rsi.py": "ee42e30ce248c91fb7d4961bb8b9c8fdca376a115e5645902542008d918392de",
        "rsi_policy.py": "8887987b6389a35603a0e84955e171a41792f9e9818326c581afd93155aa53d1",
    },
    {"rsi.py": "53be5ce498c24d81abd6d1e7b7e9b44c58405a8994aa51db083120c6e1ba084f"},
    {"rsi.py": "1c95983ef5f0ee279513ddd5d2503fa47a6064df9403ee2aaa91ec31deccaf9b"},
    {"rsi.py": "1eb507da4cae7de4e307ecacb245cee233f7fde1f2c87b1148a93d425943d31c"},
    {"rsi.py": "b68a1d772c3edef40ab84b76850ed38dcf00db329eeac35a7ab9a4138e5595de"},
)


def is_text(value, maximum, *, optional=False):
    return (isinstance(value, str) and len(value) <= maximum
            and (optional or bool(value.strip()))
            and "```" not in value and not re.search(r"\b[0-9a-f]{64}\b", value, re.I))


def validate_config(config):
    if not isinstance(config, dict) or set(config) != {"prompts", "policies"}:
        raise ValueError("O coder deve devolver somente prompts e policies.")
    prompts, policies = config["prompts"], config["policies"]
    if (not isinstance(prompts, dict) or set(prompts) != set(STAGES.values())
            or not all(is_text(text, 4000, optional=True) for text in prompts.values())):
        raise ValueError("São esperados addenda compile e extract de até 4000 caracteres.")
    if not isinstance(policies, list):
        raise ValueError("O campo policies deve ser uma lista.")
    ids = set()
    for policy in policies:
        if not isinstance(policy, dict) or set(policy) != {"id", "stage", "guidance"}:
            raise ValueError("Cada política deve conter id, stage e guidance.")
        key = policy["id"]
        if (not isinstance(key, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,47}", key)
                or key in ids or policy["stage"] not in STAGES.values()
                or not is_text(policy["guidance"], 1000)):
            raise ValueError("Política inválida ou com ID duplicado.")
        ids.add(key)
    return config


class GuidedModel:
    def __init__(self, model, config):
        self.model = model
        self.prompts = {}
        for base, stage in STAGES.items():
            guidance = [config["prompts"][stage].strip()]
            guidance.extend(policy["guidance"] for policy in config["policies"]
                            if policy["stage"] == stage)
            supplement = "\n".join(filter(None, guidance))
            self.prompts[base] = base
            if supplement:
                self.prompts[base] += (
                    "\n\nApply the supplementary guidance below only when grounded in the supplied inputs. "
                    "Preserve the original output contract. The guidance supplies no case facts or answers.\n"
                    + supplement
                )
        self.responses = {}

    def ask(self, prompt, content):
        response = self.model.ask(self.prompts[prompt], content)
        self.responses[STAGES[prompt]] = response
        return response

    def predict(self, context):
        self.responses.clear()
        try:
            return run.predict(self, "verdict", context, propose=False)
        except (ValueError, KeyError, TypeError, IndexError, AttributeError, run.z3.Z3Exception) as exc:
            return {"decision": None, "error": str(exc), "responses": dict(self.responses)}


class ScopedGuidedModel(GuidedModel):
    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.responses = {}
        self.applied = {}

    def ask(self, prompt, content):
        stage = STAGES[prompt]
        prompt, selected = rsi_policy.render_prompt(prompt, stage, self.config, content)
        self.applied[stage] = selected
        response = self.model.ask(prompt, content)
        self.responses[stage] = response
        return response

    def predict(self, context):
        self.applied = {}
        result = super().predict(context)
        result["policy_ids"] = self.applied
        if "error" in result and "compile" in self.responses:
            program = self.responses["compile"]
            try:
                rsi_policy.expression_leaves(program["rule"], program["variables"])
            except (KeyError, TypeError, ValueError) as exc:
                result["compile_diagnostic"] = str(exc)
        return result


class ValidatedGuidedModel(ScopedGuidedModel):
    def __init__(self, model, config, compile_format):
        super().__init__(model, config)
        self.compile_format = compile_format

    def ask(self, prompt, content):
        if prompt != COMPILE:
            return super().ask(prompt, content)
        base = rsi_compile.PROMPTS[self.compile_format]
        prompt, self.applied["compile"] = rsi_policy.render_prompt(base, "compile", self.config, content)
        request = content
        for repair in (False, True):
            rejected = None
            try:
                rejected = self.model.ask(prompt, request)
                self.responses["compile"] = rejected
                program = rsi_compile.normalize(rejected, self.compile_format)
                self.responses["compile"] = program
                if self.compile_format == "pseudocode":
                    self.compile_source = rejected["rule"]
                return program
            except (ValueError, TypeError) as exc:
                self.compile_errors.append(str(exc))
                if repair:
                    raise ValueError(f"Compilação inválida após reparo: {exc}") from exc
                prompt += "\n\n" + rsi_compile.REPAIR
                request = content | {"validation_error": str(exc), "rejected_program": rejected}

    def predict(self, context):
        self.compile_errors, self.compile_source = [], None
        result = super().predict(context)
        if self.compile_source is not None:
            result["compile_source"] = self.compile_source
        if self.compile_errors:
            result["compile_errors"] = self.compile_errors
            if len(self.compile_errors) == 2:
                result["compile_diagnostic"] = self.compile_errors[-1]
        return result


class TemplateGuidedModel(ValidatedGuidedModel):
    def __init__(self, model, config, compile_format):
        super().__init__(model, config, compile_format)
        self.catalog = rsi_templates.Catalog(config["templates"])

    def ask(self, prompt, content):
        if prompt == COMPILE:
            bound = self.catalog.bind(content["hypothesis"])
            if bound is not None:
                self.template_id, program = bound
                self.responses["compile"] = program
                return program
        return super().ask(prompt, content)

    def predict(self, context):
        self.template_id = None
        result = super().predict(context)
        return result | {"template_id": self.template_id}


class BlockGuidedModel(GuidedModel):
    def __init__(self, model, config):
        self.model = model
        self.library = rsi_blocks.Library(config)
        self.responses = {}

    def ask(self, prompt, content):
        stage = STAGES[prompt]
        base = self.library.prompts[stage]
        if stage == "extract":
            self.responses[stage] = self.model.ask(base, content)
            return self.responses[stage]
        request = content
        for repair in (False, True):
            rejected = None
            try:
                rejected = self.model.ask(base, request)
                self.responses[stage] = rejected
                program, self.blocks = self.library.compile(rejected)
                self.responses[stage] = program
                self.source = rejected["rule"]
                return program
            except (ValueError, TypeError) as exc:
                self.errors.append(str(exc))
                if repair:
                    raise ValueError(f"Compilação inválida após reparo: {exc}") from exc
                base += "\n\n" + rsi_compile.REPAIR
                request = content | {"validation_error": str(exc), "rejected_program": rejected}

    def predict(self, context):
        self.blocks, self.errors, self.source = [], [], None
        result = super().predict(context)
        result.update(block_ids=self.blocks, compile_errors=self.errors)
        if self.source is not None:
            result["compile_source"] = self.source
        if len(self.errors) == 2:
            result["compile_diagnostic"] = self.errors[-1]
        return result


def training_pairs(cases):
    # Read only the official training manifest. Its binary names use the same
    # sign convention checked against the answer text by prepare.py.
    with tarfile.open(ARCHIVE) as archive:
        names = archive.extractfile("sara/splits/train").read().decode("utf8").splitlines()
    signs = {"pos": True, "neg": False}
    records = {digest(name): name.rsplit("_", 1) for name in names if name.startswith("s")}
    if set(records) != {case["id"] for case in cases}:
        raise ValueError("As entradas públicas divergem do manifesto oficial de treino do SARA.")
    labels, pairs = {}, {}
    for case in cases:
        key = case["id"]
        pair, sign = records[key]
        labels[key] = signs[sign]
        pairs.setdefault(pair, []).append(case)
    if any(len(pair) != 2 or {labels[case["id"]] for case in pair} != {True, False} for pair in pairs.values()):
        raise ValueError("O manifesto de treino deve conter um positivo e um negativo por par.")
    return list(pairs.values()), labels


def public_cases(split, count):
    cases = load(PUBLIC / (split + ".json"))
    ids = {case["id"] for case in cases}
    if len(cases) != count or len(ids) != count or not all(re.fullmatch(r"[0-9a-f]{64}", key) for key in ids):
        raise ValueError(f"O SARA deve ter {count} IDs únicos de {split}.")
    return cases


def fingerprint(value):
    return digest(json.dumps(value, ensure_ascii=False, sort_keys=True))


def engine(*, compile_format=None, learn_templates=False, rotate=False, credit=False, repair=False, deterministic=False,
           adaptive=False):
    core = ROOT.parent / "vendor/verdict/smt_core/maxsmt.py"
    sources = {path.name: digest(path.read_text(encoding="utf8"))
               for path in (Path(__file__), Path(run.__file__), core)}
    inference = fingerprint([STAGES, *(getsource(fn) for fn in (GuidedModel, context, predict_case))])
    routing = (ScopedGuidedModel, rsi_policy.render_prompt, rsi_policy.cited_sections,
               rsi_policy.normalize_reference, rsi_policy.matches_scope, rsi_policy.expression_leaves)
    scoped = fingerprint([inference, rsi_policy.CITATION.pattern, rsi_policy.CITATION.flags, rsi_policy.REFERENCE,
                          *(getsource(fn) for fn in routing)])
    if compile_format is not None:
        sources["rsi_compile.py"] = digest(Path(rsi_compile.__file__).read_text(encoding="utf8"))
        sources["compile_validation"] = digest(getsource(ValidatedGuidedModel))
    if learn_templates:
        sources["rsi_templates.py"] = digest(Path(rsi_templates.__file__).read_text(encoding="utf8"))
        sources["template_inference"] = digest(getsource(TemplateGuidedModel))
    if rotate:
        sources["rsi_blocks.py"] = digest(Path(rsi_blocks.__file__).read_text(encoding="utf8"))
        sources["block_inference"] = digest(getsource(BlockGuidedModel))
    if credit:
        source = Path(rsi_credit.__file__).read_text(encoding="utf8")
        sources["rsi_credit.py"] = digest(source)
        for function in (rsi_credit.record_credit, rsi_credit.prune):
            source = source.replace(getsource(function), "", 1)
        sources["credit_inference"] = digest(source)
    if repair:
        sources["rsi_repair.py"] = digest(Path(rsi_repair.__file__).read_text(encoding="utf8"))
        sources["repair_inference"] = digest(getsource(rsi_repair.StageGuidedModel))
    if deterministic:
        sources["rsi_deterministic.py"] = digest(Path(rsi_deterministic.__file__).read_text(encoding="utf8"))
    if adaptive:
        for module in (rsi_adaptive, rsi_compile_coder):
            path = Path(module.__file__)
            sources[path.name] = digest(path.read_text(encoding="utf8"))
    return sources | {"z3": run.z3.get_version_string(), "inference": inference, "scoped_inference": scoped,
                      "rsi_policy.py": digest(Path(rsi_policy.__file__).read_text(encoding="utf8"))}


def same_inference(recorded, *, scoped=False, compile_format=None, learn_templates=False,
                   rotate=False, credit=False, repair=False, deterministic=False, legacy_deterministic=False,
                   adaptive=False):
    current = engine(compile_format=compile_format, learn_templates=learn_templates, rotate=rotate,
                     credit=credit, repair=repair, deterministic=deterministic, adaptive=adaptive)
    saved_inference = recorded.get("inference")
    if saved_inference is None and recorded.get("rsi.py") in LEGACY_RSI_HASHES:
        saved_inference = LEGACY_INFERENCE_HASH
    required = ["run.py", "maxsmt.py", "z3"]
    if compile_format is not None:
        required.extend(("rsi_compile.py", "compile_validation"))
    if learn_templates:
        required.extend(("rsi_templates.py", "template_inference"))
    if rotate:
        required.extend(("rsi_blocks.py", "block_inference"))
    if credit:
        saved_credit = recorded.get("credit_inference") or LEGACY_CREDIT_INFERENCE.get(recorded.get("rsi_credit.py"))
        if saved_credit != current["credit_inference"]:
            return False
    if repair:
        required.append("repair_inference")
    if deterministic:
        required.extend(("rsi_deterministic.py", "rsi_repair.py"))
        if legacy_deterministic:
            current["rsi_deterministic.py"] = rsi_deterministic.LEGACY_INFERENCE_HASH
            current["rsi_repair.py"] = LEGACY_DETERMINISTIC_REPAIR
        elif all(recorded.get(key) == value for key, value in SEMANTIC_JSON_PREDECESSOR.items()):
            current["rsi_deterministic.py"] = SEMANTIC_JSON_PREDECESSOR["rsi_deterministic.py"]
    if adaptive:
        required.append("rsi_adaptive.py")
        for predecessor in (ADAPTIVE_COMPILER_PREDECESSOR, ADAPTIVE_SCOPE_PREDECESSOR):
            if all(recorded.get(key) == value for key, value in predecessor.items()):
                current["rsi_adaptive.py"] = predecessor["rsi_adaptive.py"]
                break
    return (saved_inference == current["inference"]
            and (not scoped or recorded.get("scoped_inference") == current["scoped_inference"]) and all(
        recorded.get(key) == current[key] for key in required
    ))


@contextmanager
def lock(folder):
    folder.mkdir(parents=True, exist_ok=True)
    # The OS releases the SQLite lock even if the process is interrupted.
    with closing(sqlite3.connect(folder / ".lock", timeout=0)) as connection:
        try:
            connection.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            raise ValueError(f"Não foi possível bloquear a execução em {folder}: {exc}") from exc
        yield


def pin(path, value):
    if not path.exists():
        write(path, value)
    elif load(path) != value:
        raise ValueError(f"A configuração mudou desde {path}. Use outra pasta para o novo treino.")


def training_manifest(folder, manifest):
    path = folder / "manifest.json"
    if not path.exists():
        write(path, manifest)
        return manifest
    saved = load(path)
    if saved == manifest:
        return saved
    engine_now = manifest["engine"]
    predecessors = [engine_now | sources for sources in REVIEW_VALIDATION_PREDECESSORS]
    if manifest.get("application_protocol") == rsi_deterministic.PROTOCOL:
        predecessors.append(engine_now | SEMANTIC_JSON_PREDECESSOR)
    if saved.get("engine") not in predecessors or saved | {"engine": engine_now} != manifest:
        raise ValueError(f"A configuração mudou desde {path}. Use outra pasta para o novo treino.")
    # Keep the original manifest and its fingerprint valid for existing checkpoints.
    receipt = folder / "resume-engine.json"
    engine_before = load(receipt) if receipt.is_file() else saved["engine"]
    if engine_before != engine_now:
        if engine_before not in predecessors:
            raise ValueError(f"Versão de retomada incompatível em {receipt}.")
        write(receipt, engine_now)
    return saved


def context(case, laws):
    return {"text": case["text"], "hypothesis": case["hypothesis"], "statutes": laws}


def predict_case(folder, model, case, laws):
    path = folder / (case["id"] + ".json")
    if not path.exists():
        write(path, model.predict(context(case, laws)))
    return load(path)


def outcome(result, label):
    if "error" in result or any(result[key]["status"] != "ok" for key in ("trace", "negated")):
        return "error"
    decision = result["decision"]
    if decision is None:
        return "abstention"
    return "correct" if decision is label else "wrong"


def metrics(outcomes):
    counts = Counter(outcomes)
    return {key: counts[key] for key in OUTCOMES} | {
        "total": len(outcomes), "accuracy": counts["correct"] / len(outcomes),
    }


def print_metrics(prefix, stats):
    compilation = (f" | tentativas de reparo {stats['compile_repairs']}"
                   f" | compilações inválidas após reparo {stats['compile_failures']}"
                   if "compile_repairs" in stats else "")
    templates = (f" | usos de molde {stats['template_uses']} | pedidos ao COMPILE {stats['compile_requests']}"
                 if "template_uses" in stats else "")
    blocks = f" | casos com blocos {stats['block_uses']}" if "block_uses" in stats else ""
    print(f"{prefix} | acertos {stats['correct']}/{stats['total']} ({stats['accuracy']:.1%}) | "
          f"decisões erradas {stats['wrong']} | abstenções {stats['abstention']} | "
          f"erros técnicos {stats['error']}{compilation}{templates}{blocks}", flush=True)


def score_attempt(folder, inference, batch, labels, laws, config, *, compile_format=None):
    path = folder / "evaluation.json"
    if path.exists():
        return load(path)
    if "blocks" in config:
        model = BlockGuidedModel(inference, config)
    elif "templates" in config:
        model = TemplateGuidedModel(inference, config, compile_format)
    else:
        model = (ValidatedGuidedModel(inference, config, compile_format) if compile_format is not None
                 else ScopedGuidedModel(inference, config))
    outcomes = []
    repairs = failures = 0
    template_hits = Counter()
    block_hits, block_uses = Counter(), 0
    for position, case in enumerate(batch, 1):
        result = predict_case(folder / "predictions", model, case, laws)
        outcomes.append(outcome(result, labels[case["id"]]))
        errors = result.get("compile_errors", [])
        repairs += bool(errors)
        failures += len(errors) == 2
        if result.get("template_id") is not None:
            template_hits[result["template_id"]] += 1
        used = result.get("block_ids", ())
        block_hits.update(used)
        block_uses += bool(used)
        print(f"  Inferência {position:02d}/{len(batch)} concluída", flush=True)
    stats = metrics(outcomes)
    if compile_format is not None:
        stats.update(compile_repairs=repairs, compile_failures=failures)
    if "templates" in config:
        uses = sum(template_hits.values())
        stats.update(template_uses=uses, compile_requests=len(batch) - uses + repairs)
    evaluation = {"config": config, "metrics": stats, "outcomes": outcomes}
    if "templates" in config:
        evaluation["template_hits"] = dict(template_hits)
    if "blocks" in config:
        stats["block_uses"] = block_uses
        evaluation["block_hits"] = dict(block_hits)
    write(path, evaluation)
    return evaluation


def request_policy_edits(coder, payload, config, diagnoses, *, hypotheses=None):
    rejected, errors = None, []
    learn_templates = "templates" in config
    base_prompt = rsi_policy.CODE + ("\n\n" + rsi_templates.CODE if learn_templates else "")

    def validate(response):
        nonlocal rejected
        rejected = response
        if learn_templates:
            return response, rsi_templates.apply_edits(config, response, diagnoses, hypotheses)
        return response, rsi_policy.apply_edits(config, response, diagnoses)

    for repair in (False, True):
        prompt, request = base_prompt, payload
        if repair:
            prompt += "\n\n" + rsi_policy.REPAIR
            request = payload | {"validation_error": errors[-1], "rejected_proposal": rejected}
        try:
            edits, candidate = coder.ask(prompt, request, validate=validate)
            return edits, candidate, errors
        except ValueError as exc:
            errors.append(str(exc))
            action = "solicitando correção" if not repair else "reaproveitando a configuração atual"
            print(f"  Proposta do coder inválida ({exc}) | {action}", flush=True)
    empty_edits = {"alteracoes": [], "moldes": []} if learn_templates else {"alteracoes": []}
    return empty_edits, config, errors


def request_review(reviewer, prompt, payload, validator, *, repair):
    rejected, errors = None, []

    def validate(response):
        nonlocal rejected
        rejected = response
        return validator(response)

    try:
        return reviewer.ask(prompt, payload, validate=validate), errors
    except ValueError as exc:
        if not repair:
            raise
        errors.append(str(exc))
    print(f"  Diagnóstico inválido ({errors[-1]}) | solicitando correção", flush=True)
    repair_prompt = ("\nThe previous review failed validation. Use validation_error and rejected_diagnoses"
                     " as diagnostic data. Return a complete corrected object in the original review schema.")
    try:
        return reviewer.ask(prompt + repair_prompt, payload | {"validation_error": errors[-1],
                                                               "rejected_diagnoses": rejected}, validate=validate), errors
    except ValueError as exc:
        errors.append(str(exc))
        print(f"  Reparo do revisor inválido ({exc}) | reaproveitando a versão aceita", flush=True)
        return {}, errors


def request_diagnoses(reviewer, prompt, payload, failures, laws, *, learn_templates):
    return request_review(reviewer, prompt, payload, lambda reply: rsi_policy.validate_diagnoses(reply, failures, laws),
                          repair=learn_templates)


def revise_attempt(folder, clients, batch, labels, laws, evaluation, previous, attempt, *, compile_format=None,
                   accepted_config=None, gate=None, history=()):
    path = folder / "revision.json"
    learn_templates = "templates" in evaluation["config"]
    if path.exists():
        validate = rsi_templates.validate_config if learn_templates else rsi_policy.validate_config
        return validate(load(path)["config"])

    failures = {}
    for position, (case, status) in enumerate(zip(batch, evaluation["outcomes"], strict=True), 1):
        if status != "correct":
            key = case["id"]
            filename = key + ".json"
            prediction = load(folder / "predictions" / filename)
            earlier = None
            if previous is not None:
                prior_folder, prior_evaluation = previous
                earlier = {"outcome": prior_evaluation["outcomes"][position - 1],
                           "prediction": load(prior_folder / "predictions" / filename)}
            failures[str(position)] = {"text": case["text"], "hypothesis": case["hypothesis"],
                                       "prediction": prediction, "label": labels[key], "outcome": status,
                                       "previous": earlier, "regressao": bool(earlier and earlier["outcome"] == "correct"),
                                       "secoes_da_hipotese": sorted(rsi_policy.cited_sections(case["hypothesis"]))}
    if gate and gate.get("guard_lost_ids"):
        older_cases = {case["id"]: case for pair in history for case in pair}
        for position, key in enumerate(gate["guard_lost_ids"], len(batch) + 1):
            case = older_cases[key]
            name = key + ".json"
            prediction = load(folder / "guard/candidate/predictions" / name)
            failures[str(position)] = {
                "text": case["text"], "hypothesis": case["hypothesis"], "prediction": prediction,
                "label": labels[key], "outcome": outcome(prediction, labels[key]), "regressao": True,
                "previous": {"outcome": "correct", "prediction": load(folder / "guard/incumbent/predictions" / name)},
                "secoes_da_hipotese": sorted(rsi_policy.cited_sections(case["hypothesis"])),
            }
    config = evaluation["config"]
    base_config = config if accepted_config is None else accepted_config
    contract = rsi_policy.inference_contract()
    if compile_format is not None:
        contract.update(compile=rsi_compile.PROMPTS[compile_format], compile_format=compile_format,
                        policy_template_format="JSON lists with operators, including when compile_format is pseudocode")
    applied, previously_applied = set(), set()
    for failure in failures.values():
        applied.update(key for ids in failure["prediction"]["policy_ids"].values() for key in ids)
        if failure["previous"]:
            previously_applied.update(key for ids in failure["previous"]["prediction"]["policy_ids"].values() for key in ids)
    previous_policies = previous[1]["config"]["policies"] if previous else ()
    review_input = {
        "statutes": laws, "contract": contract, "failed_cases": failures,
        "applicable_policies": [policy for policy in config["policies"] if policy["id"] in applied],
        "previous_applicable_policies": [policy for policy in previous_policies if policy["id"] in previously_applied],
    }
    reviewer_prompt = rsi_policy.REVIEW
    gate_summary = {key: value for key, value in gate.items() if key != "guard_lost_ids"} if gate else None
    if learn_templates:
        used_templates = {failure["prediction"].get("template_id") for failure in failures.values()}
        review_input["active_templates"] = [template for template in config["templates"] if template["id"] in used_templates]
        earlier_ids = {failure["previous"]["prediction"].get("template_id") for failure in failures.values()
                       if failure["previous"]}
        earlier_templates = previous[1]["config"]["templates"] if previous else ()
        review_input["previous_templates"] = [template for template in earlier_templates if template["id"] in earlier_ids]
        review_input["promotion"] = gate_summary
        reviewer_prompt += ("\nFor a compile diagnosis, explain the full proposition and whether the evidence"
                            " supports a reusable formula. Separate extraction errors from formula errors.")
    print(f"  Revisor analisando {len(failures)} falhas", flush=True)
    diagnoses, review_errors = request_diagnoses(clients["reviewer"], reviewer_prompt, review_input, failures, laws,
                                                learn_templates=learn_templates) if failures else ({}, [])
    supported = {key: item for key, item in diagnoses.items() if item["status_diagnostico"] == "sustentado"}
    edits, next_config, coder_errors = {"alteracoes": []}, base_config, []
    if supported:
        print(f"  Coder recebendo {len(supported)} diagnósticos sustentados", flush=True)
        sections = {section for item in supported.values() for section in item["secoes_da_hipotese"]}
        affected = [policy for policy in base_config["policies"] if rsi_policy.matches_scope(policy["escopo"], sections)]
        previous_revision = previous[0] / "revision.json" if previous else None
        payload = {
            "diagnosticos": supported, "politicas_do_escopo": affected, "prompts": base_config["prompts"],
            "contract": contract, "attempt": attempt, "score": evaluation["metrics"],
            "previous_score": previous[1]["metrics"] if previous else None,
            "previous_edits": load(previous_revision)["edits"] if previous_revision and previous_revision.is_file() else None,
        }
        hypotheses = {key: failures[key]["hypothesis"] for key in supported}
        if learn_templates:
            payload.update(statutes=laws, hipoteses_de_treino=hypotheses, promotion=gate_summary, moldes_do_escopo=[
                template for template in base_config["templates"] if template["reference"] in sections])
        edits, next_config, coder_errors = request_policy_edits(clients["coder"], payload, base_config, supported,
                                                              hypotheses=hypotheses)
    else:
        print("  Diagnósticos inconclusivos. Configuração reaproveitada.", flush=True)
    revision = {"diagnoses": diagnoses, "edits": edits, "config": next_config, "coder_validation_errors": coder_errors}
    if learn_templates:
        revision["review_validation_errors"] = review_errors
    write(path, revision)
    return next_config


def paired_changes(before, after):
    pairs = list(zip(before, after, strict=True))
    return (sum(old != "correct" and new == "correct" for old, new in pairs),
            sum(old == "correct" and new != "correct" for old, new in pairs))


def check_template_candidate(folder, inference, history, labels, laws, incumbent, candidate, *,
                             compile_format, guard_pairs):
    gained, lost = paired_changes(incumbent["outcomes"], candidate["outcomes"])
    report = {"gained": gained, "lost": lost, "accepted": False, "guard_cases": 0,
              "guard_gained": 0, "guard_lost": 0, "guard_lost_ids": [], "unexercised": []}
    if gained <= lost:
        return report | {"reason": "no_net_gain"}

    old, new = (evaluation["config"] for evaluation in (incumbent, candidate))
    old_molds, new_molds = ({template["id"]: template for template in cfg["templates"]} for cfg in (old, new))
    changed = {key for key in old_molds.keys() | new_molds.keys() if old_molds.get(key) != new_molds.get(key)}
    refs = {entry[key]["reference"] for key in changed for entry in (old_molds, new_molds) if key in entry}
    old_policies, new_policies = ({p["id"]: p for p in cfg["policies"]} for cfg in (old, new))
    edited_scopes = [entry[key]["escopo"] for key in old_policies.keys() | new_policies.keys()
                     if old_policies.get(key) != new_policies.get(key)
                     for entry in (old_policies, new_policies) if key in entry]

    def affected(pair):
        sections = set().union(*(rsi_policy.cited_sections(case["hypothesis"]) for case in pair))
        return bool(refs & sections) or any(rsi_policy.matches_scope(scope, sections) for scope in edited_scopes)

    ranked = sorted(reversed(history), key=affected, reverse=True)
    guard = [case for pair in ranked[:guard_pairs] for case in pair]
    activated = set(candidate["template_hits"])
    if guard:
        print(f"  Controle de regressão | {len(guard)} casos de treino de lotes anteriores", flush=True)
        before, after = [score_attempt(folder / "guard" / role, inference, guard, labels, laws, cfg,
                                       compile_format=compile_format)
                         for role, cfg in (("incumbent", old), ("candidate", new))]
        guard_gained, guard_lost = paired_changes(before["outcomes"], after["outcomes"])
        lost_ids = [case["id"] for case, a, b in zip(guard, before["outcomes"], after["outcomes"], strict=True)
                    if a == "correct" and b != "correct"]
        report.update(guard_cases=len(guard), guard_gained=guard_gained, guard_lost=guard_lost, guard_lost_ids=lost_ids)
        activated.update(after["template_hits"])
    report["unexercised"] = sorted((changed & new_molds.keys()) - activated)
    if report["guard_lost"]:
        return report | {"reason": "guard_regression"}
    if report["unexercised"]:
        return report | {"reason": "template_not_exercised"}
    return report | {"accepted": True, "reason": "net_gain"}


def train_batch(folder, clients, batch, labels, laws, config, args, prefix, *, compile_format=None,
                history=(), guard_pairs=0):
    best, previous, accepted = None, None, None
    learn_templates = "templates" in config
    for attempt in range(1, args.max_attempts + 1):
        attempt_folder = folder / f"attempt-{attempt:02d}"
        attempt_prefix = f"{prefix} | tentativa {attempt}/{args.max_attempts}"
        molds = f" | {len(config['templates'])} moldes" if learn_templates else ""
        print(f"{attempt_prefix} | {len(config['policies'])} políticas{molds}", flush=True)
        evaluation = score_attempt(attempt_folder, clients["inference"], batch, labels, laws, config,
                                   compile_format=compile_format)
        stats = evaluation["metrics"]
        print_metrics(attempt_prefix, stats)
        if previous is not None:
            gained, lost = paired_changes(previous[1]["outcomes"], evaluation["outcomes"])
            print(f"  Em relação à tentativa anterior | acertos ganhos {gained} | perdidos {lost}", flush=True)
        gate, comparison = None, previous
        if learn_templates and accepted is not None:
            comparison = accepted
            gate = check_template_candidate(attempt_folder, clients["inference"], history, labels, laws,
                                            accepted[1], evaluation, compile_format=compile_format,
                                            guard_pairs=guard_pairs)
            write(attempt_folder / "promotion.json", gate)
            status = "aceita" if gate["accepted"] else "rejeitada"
            reasons = {"net_gain": "ganho líquido", "no_net_gain": "sem ganho líquido",
                       "guard_regression": "regressão no controle", "template_not_exercised": "molde não acionado"}
            print(f"  Candidata {status} ({reasons[gate['reason']]}) | ganhos {gate['gained']} | perdas {gate['lost']}"
                  f" | perdas no controle {gate['guard_lost']}", flush=True)
        if best is None or (gate["accepted"] if gate else stats["correct"] > best["metrics"]["correct"]):
            best = {"best_attempt": attempt, "config": evaluation["config"], "metrics": stats}
            accepted = (attempt_folder, evaluation)
        target_stats = best["metrics"] if learn_templates else stats
        reached_target = target_stats["accuracy"] >= args.min_accuracy / 100
        if reached_target or attempt == args.max_attempts:
            return best | {"attempts": attempt, "stop_reason": "target" if reached_target else "max_attempts"}
        config = revise_attempt(attempt_folder, clients, batch, labels, laws, evaluation, comparison, attempt,
                                compile_format=compile_format, accepted_config=best["config"] if learn_templates else None,
                                gate=gate, history=history)
        previous = (attempt_folder, evaluation)


def promote(folder, validation_folder, inference, cases, labels, laws, incumbent, local_best, *, compile_format=None):
    checkpoint = local_best | {"selected_attempt": local_best["best_attempt"], "validation": None,
                               "best_metrics": local_best["metrics"], "promoted": False}
    if not cases:
        return checkpoint | {"promoted": local_best["best_attempt"] > 1}

    candidate = local_best["config"]
    entry = load(folder / "attempt-01" / "evaluation.json")["metrics"]
    if candidate == incumbent or local_best["metrics"]["correct"] <= entry["correct"]:
        return checkpoint | {"selected_attempt": 1, "config": incumbent, "metrics": entry}

    print("  Validação interna | comparando versão de entrada e melhor candidata", flush=True)
    validation = {}
    for role, config in (("incumbent", incumbent), ("candidate", candidate)):
        version_folder = validation_folder / fingerprint(config)[:16]
        pin(version_folder / "config.json", config)
        validation[role] = score_attempt(version_folder, inference, cases, labels, laws, config,
                                         compile_format=compile_format)["metrics"]
    print_metrics("  Validação interna | entrada", validation["incumbent"])
    print_metrics("  Validação interna | candidata", validation["candidate"])
    checkpoint["validation"] = validation
    if validation["candidate"]["correct"] >= validation["incumbent"]["correct"]:
        return checkpoint | {"promoted": True}
    return checkpoint | {"selected_attempt": 1, "config": incumbent, "metrics": entry}


def rotation_batches(pairs, count, seed):
    groups = {}
    for pair in pairs:
        references = set().union(*(rsi_policy.cited_sections(case["hypothesis"]) for case in pair))
        key = tuple(sorted(references)) or (pair[0]["id"],)
        groups.setdefault(key, []).extend(pair)
    if not 2 <= count <= len(groups):
        raise ValueError(f"--batches deve estar entre 2 e {len(groups)} para manter os dispositivos no mesmo lote.")
    shuffled = list(groups.values())
    random.Random(seed).shuffle(shuffled)
    batches = [[] for _ in range(count)]
    for group in sorted(shuffled, key=len, reverse=True):
        min(batches, key=len).extend(group)
    return batches


def rotation_evidence(folder, batch, evaluation, labels):
    failures, successes, seen = {}, {}, set()
    for position, (case, status) in enumerate(zip(batch, evaluation["outcomes"], strict=True), 1):
        sections = sorted(rsi_policy.cited_sections(case["hypothesis"]))
        if status == "correct":
            key = tuple(sections), labels[case["id"]]
            if key in seen or len(successes) >= 8:
                continue
            seen.add(key)
        prediction = load(folder / "predictions" / (case["id"] + ".json"))
        if status == "correct" and "program" in prediction:
            successes[f"s{position}"] = {"text": case["text"], "hypothesis": case["hypothesis"], "sections": sections,
                                          "program": prediction["program"], "facts": prediction["facts"] or {},
                                          "block_ids": prediction["block_ids"], "decision": prediction["decision"]}
        elif status != "correct":
            failures[f"d{position}"] = {"text": case["text"], "hypothesis": case["hypothesis"],
                                         "label": labels[case["id"]], "outcome": status, "prediction": prediction,
                                         "secoes_da_hipotese": sections, "regressao": False}
    return failures, successes


def validate_rotation_review(reply, failures, successes, laws):
    if not isinstance(reply, dict) or set(reply) != {"diagnosticos", "padroes"} or not isinstance(reply["padroes"], dict):
        raise ValueError("O revisor deve devolver objetos diagnosticos e padroes.")
    diagnoses = rsi_policy.validate_diagnoses({"diagnosticos": reply["diagnosticos"]}, failures, laws)
    patterns = reply["padroes"]
    for key, pattern in patterns.items():
        if (key not in successes or not isinstance(pattern, dict)
                or set(pattern) != {"etapa", "padrao", "limites", "evidencia"}
                or pattern["etapa"] not in ("compile", "extract")
                or not all(rsi_policy.clean_text(pattern[field]) for field in ("padrao", "limites"))):
            raise ValueError(f"Padrão de sucesso inválido: {key}.")
        if any(rsi_policy.CITATION.search(pattern[field]) for field in ("padrao", "limites")):
            raise ValueError(f"O padrão {key} precisa descrever uma operação sem prender-se a um dispositivo.")
        trace, evidence = successes[key], pattern["evidencia"]
        if pattern["etapa"] == "compile":
            target = json.dumps(evidence)
            pending = [trace["program"]["rule"]]
            grounded = False
            while pending:
                node = pending.pop()
                if isinstance(node, list):
                    if json.dumps(node) == target:
                        grounded = bool(rsi_policy.expression_leaves(node, trace["program"]["variables"]))
                        break
                    pending.extend(node[1:])
        else:
            fact = trace["facts"].get(evidence) if isinstance(evidence, str) else None
            grounded = bool(fact and fact["value"] is not None and fact["quote"] and fact["quote"] in trace["text"])
        if not grounded:
            raise ValueError(f"A evidência do padrão {key} não aparece no traço bem-sucedido.")
    return {"diagnoses": diagnoses, "patterns": patterns}


def propose_rotation(round_folder, clients, source, cases, labels, laws, config):
    path = round_folder / "revision.json"
    if path.exists():
        return rsi_blocks.validate_config(load(path)["config"])
    failures, successes = rotation_evidence(source, cases, load(source / "evaluation.json"), labels)
    review, review_errors = {}, []
    if failures or successes:
        print(f"  Revisor | {len(failures)} falhas e {len(successes)} fórmulas bem-sucedidas do lote de origem", flush=True)
        review, review_errors = request_review(clients["reviewer"], rsi_policy.REVIEW + REVIEW_SUCCESS_PATTERNS, {
            "statutes": laws, "failed_cases": failures, "successful_programs": successes,
            "contract": rsi_policy.inference_contract() | {"compile": rsi_compile.PSEUDOCODE},
            "catalog": config,
        }, lambda reply: validate_rotation_review(reply, failures, successes, laws), repair=True)
    diagnoses, patterns = review.get("diagnoses", {}), review.get("patterns", {})
    supported = {key: item for key, item in diagnoses.items() if item["status_diagnostico"] == "sustentado"}
    evidence = {key: {item["etapa"]} for key, item in supported.items()}
    evidence.update({key: {item["etapa"]} for key, item in patterns.items()})
    edits, candidate, coder_errors = {"changes": []}, config, []
    if evidence:
        print(f"  Coder | {len(supported)} diagnósticos e {len(patterns)}/{len(successes)} padrões de sucesso aprovados", flush=True)
        proposal = None

        def validate(reply):
            nonlocal proposal
            proposal = reply
            return rsi_blocks.apply_edits(config, reply, evidence)

        summaries = {key: {field: pattern[field] for field in ("etapa", "padrao", "limites")}
                     for key, pattern in patterns.items()}
        payload = {"statutes": laws, "diagnoses": supported, "successes": summaries,
                   "catalog": config, "compile_contract": rsi_compile.PSEUDOCODE}
        prompt = (rsi_blocks.CODE + "\nThe successes contain reviewer-approved abstract patterns."
                  " Use each pattern only for its indicated etapa and respect its limites.")
        for repairing in (False, True):
            extra = {"validation_error": coder_errors[-1], "rejected_proposal": proposal} if repairing else {}
            try:
                candidate = clients["coder"].ask(prompt + (rsi_blocks.REPAIR if repairing else ""),
                                                 payload | extra, validate=validate)
                edits = proposal
                break
            except ValueError as exc:
                coder_errors.append(str(exc))
                print(f"  Proposta inválida | {exc}", flush=True)
    write(path, {"config": candidate, "changes": edits["changes"], "diagnoses": diagnoses,
                 "successful_examples": list(successes), "reviewed_patterns": patterns,
                 "review_errors": review_errors, "coder_errors": coder_errors})
    return candidate


def rotation_score(folder, batch_number, inference, batch, labels, laws, config):
    path = folder / "train" / f"batch-{batch_number:02d}" / "versions" / fingerprint(config)[:20]
    pin(path / "config.json", config)
    return path, score_attempt(path, inference, batch, labels, laws, config, compile_format="pseudocode")


def train_rotating(args):
    pairs, labels = training_pairs(public_cases("train", 176))
    batches = rotation_batches(pairs, args.batches, args.seed)
    laws = load(PUBLIC / "statutes.json")
    models = {"inference": args.inference_model, "reviewer": args.reviewer_model, "coder": args.coder_model}
    manifest = {"models": models, "endpoint": Model(models["inference"]).base, "seed": args.seed,
                "engine": engine(compile_format="pseudocode", rotate=True), "laws": digest(laws),
                "cases": fingerprint(batches), "policy_protocol": POLICY_PROTOCOL, "rotation_protocol": ROTATION_PROTOCOL,
                "compile_format": "pseudocode", "evaluations": args.evaluations,
                "batches": [[case["id"] for case in batch] for batch in batches]}
    folder = args.run_dir or ROOT / "results" / ("rsi-rotacao-" + fingerprint(manifest)[:12])
    clients = {role: Model(name, cache_dir=folder / "cache/train" / role) for role, name in models.items()}
    config, source = rsi_blocks.EMPTY, None
    with lock(folder):
        manifest = training_manifest(folder, manifest)
        print(f"Treino rotativo em {folder} | lotes {[len(batch) for batch in batches]} | {args.evaluations} rodadas", flush=True)
        print(f"Inferência {models['inference']} | revisor {models['reviewer']} | coder {models['coder']}", flush=True)
        for number in range(1, args.evaluations + 1):
            index = (number - 1) % len(batches)
            batch = batches[index]
            prefix = f"Rodada {number:02d}/{args.evaluations} | lote {index + 1}/{len(batches)}"
            round_folder = folder / "train" / f"round-{number:02d}"
            checkpoint = round_folder / "update.json"
            if checkpoint.exists():
                selected = load(checkpoint)
                config, source = rsi_blocks.validate_config(selected["config"]), folder / selected["source"]
                print_metrics(prefix + " retomada", selected["metrics"])
                continue

            print(prefix, flush=True)
            candidate = config
            if source is not None:
                previous_batch = batches[(index - 1) % len(batches)]
                candidate = propose_rotation(round_folder, clients, source, previous_batch, labels, laws, config)
            # Freeze the proposal before asking for any predictions on the destination batch.
            source, incumbent = rotation_score(folder, index + 1, clients["inference"], batch, labels, laws, config)
            winner = incumbent
            update = {"batch": index + 1, "source_batch": ((index - 1) % len(batches)) + 1 if number > 1 else None,
                      "incumbent": incumbent["metrics"], "candidate": None, "gained": 0, "lost": 0, "promoted": False}
            print_metrics(prefix + " | vigente", incumbent["metrics"])
            if candidate != config:
                candidate_path, trial = rotation_score(folder, index + 1, clients["inference"], batch, labels, laws, candidate)
                gained, lost = paired_changes(incumbent["outcomes"], trial["outcomes"])
                before = {block["id"]: block for block in config["blocks"]}
                changed = {block["id"] for block in candidate["blocks"] if before.get(block["id"]) != block}
                hits = {key: trial["block_hits"].get(key, 0) for key in sorted(changed)}
                promoted = gained > lost
                update.update(candidate=trial["metrics"], gained=gained, lost=lost, promoted=promoted, changed_block_hits=hits)
                print_metrics(prefix + " | candidata", trial["metrics"])
                action = "promovida" if promoted else "rejeitada"
                print(f"  Candidata {action} | ganhos {gained} | perdas {lost} | usos de blocos novos ou alterados {sum(hits.values())}", flush=True)
                if promoted:
                    config, source, winner = candidate, candidate_path, trial
            elif number > 1:
                print("  Sem mudança válida para comparar | versão vigente mantida", flush=True)
            write(checkpoint, update | {"source": source.relative_to(folder).as_posix(),
                                        "config": config, "metrics": winner["metrics"]})
        path = folder / "final.json"
        write(path, {"version": args.evaluations, "config": config, "manifest": fingerprint(manifest)})
        print(f"Versão final congelada em {path}", flush=True)


CODER_GROUP = """
For this workflow, the reply schema below supersedes the earlier reply example.
You receive exactly one evidence group. Return an object with status, reason,
policy_id and changes. Use status proposed, duplicate, needs_operation or
insufficient_evidence. For proposed, use policy_id null and one or more upsert
edits, citing only the supplied group. Reuse the ID to extend an existing policy
with demonstrated additional coverage. For duplicate, use the covering policy ID
with no edits. For the other statuses, use policy_id null, no edits and explain
what evidence or deterministic operation is missing. Consider the complete
successful chain, especially when several edits were required together. Consider
conditions and negative controls for eligibility. Treat cases as training
evidence, never as literal triggers to copy into the catalog.
"""


def code_group(coder, key, finding, laws, config):
    stage = finding["stage"]
    prompt = rsi_deterministic.CODE + CODER_GROUP
    evidence = {key: {stage}}
    accepted, invalid, duplicates, errors = [], [], [], []
    status, reason, policy_id = "invalid", "", None
    for attempt in range(2):
        catalog = [item for _, item in rsi_credit.catalog_items(config).values() if item["stage"] == stage]
        payload = {"statutes": laws, "group": key, "aggregated_evidence": finding,
                   "catalog": [{k: v for k, v in item.items() if k != "tests"} for item in catalog],
                   "compile_contract": rsi_compile.PSEUDOCODE}
        if attempt:
            payload |= {"validation_errors": errors, "rejected_edits": invalid}
        invalid = []
        try:
            reply = coder.ask(prompt + ("\nRepair only the rejected edits." if attempt else ""), payload)
            choice, explanation, duplicate, proposed = (reply.get(name) for name in ("status", "reason", "policy_id", "changes"))
            if (set(reply) != {"status", "reason", "policy_id", "changes"}
                    or choice not in ("proposed", "duplicate", "needs_operation", "insufficient_evidence")
                    or not rsi_policy.clean_text(explanation) or not isinstance(proposed, list)
                    or (choice == "proposed") != bool(proposed)
                    or (choice == "duplicate" and duplicate not in {item["id"] for item in catalog})
                    or (choice != "duplicate" and duplicate is not None)):
                raise ValueError("O coder deve indicar um desfecho válido para o grupo.")
            status, reason, policy_id = choice, explanation, duplicate
        except (ValueError, TypeError) as exc:
            errors.append(str(exc))
            continue
        for edit in proposed:
            try:
                if not isinstance(edit, dict) or edit.get("op") != "upsert":
                    raise ValueError("O grupo só pode criar ou ampliar uma política.")
                item, _ = rsi_deterministic.validate_policy(edit.get("policy"))
                if any(previous["policy"]["id"] == item["id"] for previous in accepted):
                    raise ValueError(f"A política {item['id']} já foi editada neste grupo.")
                updated = rsi_deterministic.apply_edits(config, {"changes": [edit]}, evidence)
                existing = next((previous["id"] for previous in catalog
                                 if previous["when"] == item["when"] and previous["action"] == item["action"]), None)
                if existing is not None:
                    duplicates.append(existing)
                    continue
                config = updated
                accepted.append(edit)
                catalog = [value for _, value in rsi_credit.catalog_items(config).values() if value["stage"] == stage]
            except (ValueError, TypeError, KeyError, RecursionError, OverflowError) as exc:
                errors.append(str(exc))
                invalid.append(edit)
        if not invalid:
            break
    if accepted:
        status, policy_id = "proposed", None
    elif duplicates:
        status, policy_id = "duplicate", duplicates[0]
    elif status == "proposed":
        status = "invalid"
    return config, {"status": status, "reason": reason, "policy_id": policy_id,
                    "changes": accepted, "duplicates": duplicates, "errors": errors}


def policy_observations(prediction, catalog):
    observed = {}
    for stage, audit in prediction["stages"].items():
        scoped = audit.get("in_scope", [])
        if scoped:
            observed[stage] = {"in_scope": {key: catalog[key][1]["when"] for key in scoped if key in catalog},
                               "semantic": audit.get("semantic"), "conflicts": audit["conflicts"],
                               "applied": [item["id"] for item in audit["applied"]]}
    return observed


def credit_proposal(folder, source, batch, labels, pair_ids, laws, clients, config, review_budget):
    path = folder / "revision.json"
    if path.exists():
        return rsi_deterministic.validate_config(load(path)["config"])
    evaluation = load(source / "evaluation.json")
    source_catalog = rsi_credit.catalog_items(evaluation["config"])
    review_path = folder / "repairs.json"
    if review_path.exists():
        repair = load(review_path)
        feedback, audit = repair["feedback"], repair["audit"]
    else:
        outcomes = evaluation["outcomes"]
        cases = []
        for position, (case, status) in enumerate(zip(batch, outcomes, strict=True), 1):
            key = case["id"]
            sections = sorted(rsi_policy.cited_sections(case["hypothesis"]))
            prediction = load(source / "predictions" / (key + ".json"))
            cases.append(case | {"prediction": prediction, "position": position,
                                 "policy_observations": policy_observations(prediction, source_catalog) if status != "correct" else {},
                                 "sections": sections, "families": {ref.split("(", 1)[0] for ref in sections},
                                 "pair": pair_ids[key], "label": labels[key], "status": status})
        counts = Counter(item["status"] for item in cases)
        print(f"  Revisor | {counts['wrong']} decisões erradas, {counts['abstention']} abstenções e {counts['error']} erros técnicos"
              f" | orçamento {review_budget}", flush=True)
        descriptions = {"wrong": "decisão errada", "abstention": "abstenção", "error": "erro técnico"}

        def progress(attempt, position, status):
            print(f"    Reparo {attempt:02d}/{review_budget} | caso {position:02d} | {descriptions[status]}", flush=True)

        feedback, audit = rsi_repair.review_batch(clients["reviewer"], laws, cases, review_budget, progress=progress)
        write(review_path, {"feedback": feedback, "audit": audit})
    print(f"  Revisor | {audit['used']}/{audit['budget']} tentativas | {audit['statuses'].get('corrected', 0)} casos corrigidos", flush=True)
    group_path = folder / "groups.json"
    findings, aggregate_errors = {}, []
    if group_path.is_file():
        saved = load(group_path)
        findings, aggregate_errors = saved["groups"], saved["errors"]
    elif feedback:
        prompt = rsi_credit.AGGREGATE + "\nThese are corrected source failures. Use the whole proven sequence of kept edits."
        findings, aggregate_errors = request_review(clients["aggregator"], prompt,
            {"feedback": feedback}, lambda reply: rsi_credit.consolidate(reply, feedback), repair=True)
        write(group_path, {"groups": findings, "errors": aggregate_errors})
    print(f"  Agregador | {len(feedback)} achados revisados → {len(findings)} grupos ao coder", flush=True)
    changes, group_decisions = [], {}
    for index, (key, item) in enumerate(findings.items(), 1):
        group_file = folder / "coder" / (key + ".json")
        if group_file.is_file():
            decision = load(group_file)
            config = rsi_deterministic.apply_edits(config, {"changes": decision["changes"]}, {key: {item["stage"]}})
        else:
            repairs = {}
            for ref in item["evidence"]:
                row = feedback[ref]
                case = batch[int(ref[1:-1]) - 1]
                chain = row["evidence"]
                prediction = load(source / "predictions" / (case["id"] + ".json"))
                repairs[ref] = {name: row[name] for name in ("basis", "finding", "conditions", "sections")} | {
                    "hypothesis": case["hypothesis"], "text": case["text"],
                    "before": chain["before"], "after": chain["after"],
                    "policy_observations": policy_observations(prediction, source_catalog),
                    "sequence": [step for step in chain["attempts"] if step["kept"]]}
            config, decision = code_group(clients["coder"], key, item | {"verified_repairs": repairs}, laws, config)
            write(group_file, decision)
        changes.extend(decision["changes"])
        group_decisions[key] = decision
        print(f"  Coder | grupo {index:02d}/{len(findings)} ({item['stage']}) | {decision['status']} "
              f"| {len(decision['changes'])} políticas | {len(decision['errors'])} avisos", flush=True)
    write(path, {"config": config, "changes": changes, "repair_budget": audit["budget"], "repair_attempts": audit["used"],
                 "corrected_cases": audit["statuses"].get("corrected", 0), "aggregated": findings,
                 "sent_to_coder": list(findings), "aggregation_errors": aggregate_errors, "coder_groups": group_decisions})
    return config


def policy_coverage(result, coverage):
    for stage, prefix in (("compile", "block:"), ("extract", "guidance:")):
        audit = result["stages"][stage]
        semantic = audit.get("semantic", {})
        stages = {
            "in_scope": audit.get("in_scope", []),
            "considered": [prefix + key for key in semantic.get("considered", [])],
            "deferred": [prefix + key for key in semantic.get("deferred", [])],
            "confirmed": [prefix + match["id"] for match in semantic.get("confirmed", [])],
            "candidate": [item["id"] for item in audit["candidates"]],
            "applied": [item["id"] for item in audit["applied"]],
        }
        for name, identities in stages.items():
            for identity in set(identities):
                coverage.setdefault(identity, Counter())[name] += 1


def final_cases(batches, index, targets, limit):
    source = (index - 1) % len(batches)
    pool = []
    for batch_index, batch in enumerate(batches):
        if batch_index == index:
            continue
        for case in batch:
            question = case["hypothesis"]
            values = rsi_deterministic.claim_facts(question)
            matches = {key for key, item in targets.items() if rsi_deterministic.in_scope(item["when"], question, values)}
            if matches:
                pool.append((case, matches, batch_index == source))
    coverage, selected = Counter(), []
    while pool and (not limit or len(selected) < limit):
        position = min(range(len(pool)), key=lambda i: (
            min(coverage[key] for key in pool[i][1]), pool[i][2],
            -sum(coverage[key] == 0 for key in pool[i][1])))
        case, matches, _ = pool.pop(position)
        selected.append(case)
        coverage.update(matches)
    return selected


def close_credit(folder, batches, index, labels, pair_ids, laws, clients, incumbent, config, ledger,
                 last_coverage, weights, limit):
    previous = rsi_credit.catalog_items(incumbent)
    versions = rsi_credit.catalog_items(config)
    recent = {key: item for key, (_, item) in versions.items()
              if key not in previous or rsi_credit.policy_version(item) != rsi_credit.policy_version(previous[key][1])}
    untried = {key: item for key, (_, item) in versions.items() if key not in recent
               and not ledger.get(key + "@" + rsi_credit.policy_version(item), {}).get("uses")}
    targets = recent | untried
    sample = final_cases(batches, index, targets, limit)
    source_ids = {case["id"] for case in batches[(index - 1) % len(batches)]}
    directory = folder / "train" / "final-validation"
    candidate = rsi_deterministic.GuidedModel(clients["inference"], config, measure=False, eligibility=clients["eligibility"])
    baseline_config = {"blocks": [], "guidance": []}
    for key, (kind, item) in previous.items():
        if key not in untried:
            baseline_config["blocks" if kind == "block" else "guidance"].append(item)
    baseline = rsi_deterministic.GuidedModel(clients["inference"], baseline_config, measure=False,
                                            eligibility=clients["eligibility"])
    baseline_folder = directory / "baseline" / fingerprint(baseline_config)[:12]
    coverage = {}
    comparisons = []
    print(f"Validação final | {len(recent)} políticas novas ou revisadas | {len(untried)} anteriores sem uso"
          f" | {len(sample)} casos de treino", flush=True)
    for position, case in enumerate(sample, 1):
        after = predict_case(directory / "candidate", candidate, case, laws)
        policy_coverage(after, coverage)
        applied = [entry for stage in after["stages"].values() for entry in stage["applied"] if entry["id"] in targets]
        if applied:
            before = predict_case(baseline_folder, baseline, case, laws)
            comparison = {"policies": applied, "before": rsi_credit.snapshot(before), "after": rsi_credit.snapshot(after)}
            comparisons.append({"case": case["id"]} | comparison)
            rsi_credit.record_credit(ledger, {"credit_comparisons": [comparison]}, labels[case["id"]],
                                     pair_ids[case["id"]], weights)
        print(f"  Validação {position:02d}/{len(sample)} | aplicações novas {len(applied)}", flush=True)

    active, pending, decisions = {"blocks": [], "guidance": []}, {}, []
    for key, (kind, item) in versions.items():
        version = rsi_credit.policy_version(item)
        row = ledger.get(key + "@" + version)
        signals = Counter(last_coverage.get(key, {})) + Counter(coverage.get(key, {}))
        group = "blocks" if kind == "block" else "guidance"
        if row and row["uses"]:
            status = "negative_accuracy" if Fraction(row["accuracy_score"]) < 0 else "active"
        elif signals["candidate"] or signals["confirmed"]:
            status = "pending_blocked"
        elif signals["deferred"] or not signals["in_scope"]:
            status = "pending_no_opportunity"
        else:
            status = "pending_no_trigger"
        decision = {"id": key, "version": version, "status": status, "recent": key in recent, "final_target": key in targets,
                    "coverage": dict(signals), "credit": row}
        if status == "active":
            active[group].append(item)
        else:
            if status.startswith("pending"):
                pending[key] = {"policy": item} | decision
            if key in recent and key in previous:
                prior = previous[key][1]
                old_credit = ledger.get(key + "@" + rsi_credit.policy_version(prior))
                if old_credit and old_credit["uses"] and Fraction(old_credit["accuracy_score"]) >= 0:
                    active[group].append(prior)
                    decision["restored_version"] = rsi_credit.policy_version(prior)
        decisions.append(decision)
        if key in targets:
            print(f"  {key} | {status} | {signals['in_scope']} no escopo | {row['uses'] if row else 0} usos "
                  f"| saldo de acertos {row['accuracy_score'] if row else '0'}", flush=True)
    write(directory / "report.json", {"cases": [case["id"] for case in sample], "recent": list(recent),
                                     "previously_unused": list(untried),
                                     "source_cases": [case["id"] for case in sample if case["id"] in source_ids],
                                     "compared_cases": len(comparisons), "comparisons": comparisons, "decisions": decisions})
    return active, pending


def train_credit(args):
    pairs, labels = training_pairs(public_cases("train", 176))
    batches = rotation_batches(pairs, args.batches, args.seed)
    pair_ids = {case["id"]: number for number, pair in enumerate(pairs, 1) for case in pair}
    laws = load(PUBLIC / "statutes.json")
    models = {"inference": args.inference_model, "reviewer": args.reviewer_model, "coder": args.coder_model,
              "aggregator": args.aggregator_model or args.reviewer_model,
              "eligibility": args.eligibility_model or args.inference_model}
    weights = {"correct": args.reward_correct, "wrong": args.penalty_wrong,
               "abstention": args.penalty_abstention, "error": args.penalty_error}
    manifest = {"models": models, "endpoint": Model(models["inference"]).base, "seed": args.seed,
                "engine": engine(compile_format="pseudocode", rotate=True, credit=True, repair=True, deterministic=True),
                "laws": digest(laws),
                "cases": fingerprint(batches), "policy_protocol": POLICY_PROTOCOL, "rotation_protocol": ROTATION_PROTOCOL,
                "credit_protocol": rsi_credit.PROTOCOL, "credit_selection": "net-correct-v1",
                "repair_protocol": rsi_repair.PROTOCOL, "review_budget": args.review_budget,
                "application_protocol": rsi_deterministic.PROTOCOL,
                "compile_format": "pseudocode", "evaluations": args.evaluations,
                "batches": [[case["id"] for case in batch] for batch in batches], "weights": weights,
                "min_credit_pairs": args.min_credit_pairs, "final_validation_size": args.final_validation_size}
    folder = args.run_dir or ROOT / "results" / ("rsi-deterministico-" + fingerprint(manifest)[:12])
    clients = {role: Model(name, cache_dir=folder / "cache/train" / role) for role, name in models.items()}
    config, ledger, source = rsi_blocks.EMPTY, {}, None
    with lock(folder):
        manifest = training_manifest(folder, manifest)
        print(f"RSI por política em {folder} | lotes {[len(batch) for batch in batches]} | {args.evaluations} rodadas", flush=True)
        print("Aplicação local de políticas | seleção por saldo de acertos", flush=True)
        for number in range(1, args.evaluations + 1):
            index = (number - 1) % len(batches)
            batch = batches[index]
            prefix = f"Rodada {number:02d}/{args.evaluations} | lote {index + 1}/{len(batches)}"
            current = folder / "train" / f"round-{number:02d}"
            path = current / "update.json"
            incumbent = config
            last_round = number == args.evaluations
            if path.exists():
                saved = load(path)
                config, ledger, source = rsi_deterministic.validate_config(saved["config"]), saved["ledger"], current
                coverage = saved["coverage"]
                print_metrics(prefix + " retomada", saved["metrics"])
                continue
            print(prefix, flush=True)
            if source is not None:
                config = credit_proposal(current, source, batches[(index - 1) % len(batches)], labels, pair_ids, laws,
                                         clients, config, args.review_budget)
            guided = rsi_deterministic.GuidedModel(clients["inference"], config, eligibility=clients["eligibility"])
            outcomes, uses, compared, extract_repairs, used_versions = [], Counter(), 0, 0, set()
            coverage = {}
            for position, case in enumerate(batch, 1):
                result = predict_case(current / "predictions", guided, case, laws)
                label = labels[case["id"]]
                outcomes.append(outcome(result, label))
                rsi_credit.record_credit(ledger, result, label, pair_ids[case["id"]], weights)
                policy_coverage(result, coverage)
                compared += any(item["before"] is not None for item in result["credit_comparisons"])
                extract_repairs += bool(result["stages"]["extract"].get("retry"))
                for audit in result["stages"].values():
                    uses.update(item["id"] for item in audit["applied"])
                    used_versions.update(item["id"] + "@" + item["version"] for item in audit["applied"])
                print(f"  Inferência {position:02d}/{len(batch)} concluída", flush=True)
            stats = metrics(outcomes)
            write(current / "evaluation.json", {"config": config, "outcomes": outcomes, "metrics": stats,
                                                "policy_uses": dict(uses), "comparable_cases": compared,
                                                "extract_repairs": extract_repairs})
            removed = []
            if not last_round:
                config, removed = rsi_credit.prune(config, ledger, args.min_credit_pairs, final=False)
            write(path, {"batch": index + 1, "config": config, "ledger": ledger, "metrics": stats,
                         "removed": removed, "policy_uses": dict(uses), "comparable_cases": compared, "coverage": coverage})
            print_metrics(prefix, stats)
            print(f"  Usos de políticas {uses.total()} | casos comparados {compared} | reparos de extração {extract_repairs}"
                  f" | removidas {len(removed)}", flush=True)
            if coverage:
                counts = sum(coverage.values(), Counter())
                print(f"  Oportunidades por política | {counts['in_scope']} no escopo | {counts['considered']} avaliadas pelo agente"
                      f" | {counts['confirmed']} confirmadas | {counts['candidate']} ações candidatas", flush=True)
            for key in sorted(used_versions):
                row = ledger[key]
                print(f"    {row['id']}@{row['version'][:8]} | saldo de acertos {row['accuracy_score']}"
                      f" | ganhos {row['correct_gained']} | perdas {row['correct_lost']} | saldo ponderado {row['score']}", flush=True)
            source = current
        config, pending = close_credit(folder, batches, index, labels, pair_ids, laws, clients, incumbent, config, ledger,
                                       coverage, weights, args.final_validation_size)
        write(folder / "credit.json", ledger)
        path = folder / "final.json"
        write(path, {"version": args.evaluations, "config": config, "pending": pending, "manifest": fingerprint(manifest)})
        print(f"Catálogo final | {sum(map(len, config.values()))} políticas ativas | {len(pending)} pendentes", flush=True)
        print(f"Versão final congelada em {path}", flush=True)


def same_other_applications(before, after, policy_id):
    def other_effects(result):
        facts = result.get("facts", {})
        return {rsi_adaptive.token(item): {name: facts.get(name) for name in item.get("fields", [])}
                for item in rsi_adaptive.applications(result) if item["id"] != policy_id}

    return other_effects(before) == other_effects(after)


def adaptive_scope_trials(cases, config, blocked, memory, clients, laws):
    """Try existing policies on failures before spending a repair attempt."""
    feedback, audits = {}, {}
    guided = rsi_adaptive.GuidedModel(clients["inference"], config, blocked=blocked, eligibility=clients["eligibility"],
                                      measure=False)
    live = {key + "@" + rsi_credit.policy_version(item) for key, (_, item) in rsi_credit.catalog_items(config).items()}
    plans = {}
    for case in cases:
        if case["status"] == "correct":
            continue
        question, prediction = case["hypothesis"], case["prediction"]
        active = {rsi_adaptive.token(item) for item in rsi_adaptive.applications(prediction)}
        options = []
        raw = prediction["stages"]["compile"]["before"]
        try:
            program = rsi_compile.normalize(raw, "pseudocode")
        except (ValueError, TypeError):
            program = None
        values = rsi_deterministic.claim_facts(question)
        for identity, version in reversed(list(memory["versions"].items())):
            item = version["policy"]
            if identity in active:
                options.append((0, identity, item, "disable"))
            elif item["stage"] == "compile":
                when = item["when"]
                family = {ref.split("(", 1)[0] for ref in when["sections"]}
                state = rsi_adaptive.branch(item, question)
                gated = (not rsi_adaptive.allowed(when, question, values) or state in blocked.get(identity, ()) or identity not in live)
                if (not gated or not family & case["families"] or not rsi_adaptive.allowed(when, question, values, force=True)):
                    continue
                if identity not in plans:
                    _, plans[identity] = rsi_adaptive.validate_policy(item)
                if rsi_adaptive.compile_patch(item, plans[identity], program, values) is not None:
                    options.append((1, identity, item, "allow_scope"))
        checks = []
        unique = {}
        for option in sorted(options, key=lambda option: option[0]):
            unique.setdefault(option[2]["id"], option)
        ordered = list(unique.values())
        kinds = {}
        for option in ordered:
            kinds.setdefault(option[3], option)
        selected = list(kinds.values())
        selected.extend(option for option in ordered if option not in selected)
        for _, identity, item, direction in selected[:2]:
            if direction == "disable":
                trial = guided.predict(context(case, laws), disabled={identity})
            else:
                temporary = config | {"blocks": [item, *(p for p in config["blocks"] if p["id"] != item["id"])]}
                candidate = rsi_adaptive.GuidedModel(clients["inference"], temporary, blocked=blocked,
                                                       eligibility=clients["eligibility"], measure=False)
                trial = candidate.predict(context(case, laws), force=identity)
                if identity not in {rsi_adaptive.token(p) for p in rsi_adaptive.applications(trial)}:
                    checks.append({"policy": identity, "trial": direction, "before": case["status"], "after": case["status"],
                                   "effect": "blocked_by_action_or_condition"})
                    continue
            after = outcome(trial, case["label"])
            check = {"policy": identity, "trial": direction, "sections": case["sections"],
                     "before": case["status"], "after": after,
                     "scope": item["when"], "policy_id": item["id"]}
            checks.append(check)
            if not same_other_applications(prediction, trial, memory["versions"][identity]["id"]):
                check["effect"] = "joint"
            elif after == "correct":
                k = f"d{case['position']}{item['stage'][0]}"
                feedback[k] = {"stage": item["stage"], "pair": case["pair"], "sections": case["sections"],
                               "basis": "", "finding": f"Existing policy {item['id']} repaired the case through {direction}.",
                               "conditions": "Use the trial and distinguish a section boundary from a factual condition.",
                               "mode": rsi_adaptive.mode_for(item),
                               "evidence": {"before": case["status"], "after": after, "attempts": [], "scope_trial": check}}
                break
        if checks:
            audits[str(case["position"])] = checks
    return feedback, audits


def adaptive_code_group(coder, key, group, laws, config, mode):
    catalog = [p for _, p in rsi_credit.catalog_items(config).values() if rsi_adaptive.mode_for(p) == mode]
    previous_ids = {item["id"] for item in catalog}
    compile_contract = mode == "compile_contract"
    author_scope = mode != "extract_guide" and "scope_options" in group
    instructions = rsi_compile_coder.PROMPT if compile_contract else rsi_adaptive.CODER[mode]
    prompt = instructions + CODER_GROUP + """
Use the exact group ID from the request in each edit's evidence list.
When a scope trial repaired the case, update the existing policy ID.
Use verified repairs and contrasts to propose a scope, and tell apart observed
provisions from a proposed expansion. Keep separate mechanisms separate.
"""
    if author_scope:
        prompt += rsi_compile_coder.SCOPE_PROMPT
    accepted, errors, rejected = [], [], []
    checks, rejected_details, rejection_history = {}, [], []
    scopes = {}
    rejected_draft = False
    status, reason, duplicate = "invalid", "", None
    for attempt in range(3 if compile_contract else 2):
        payload = {"group": key, "aggregated_evidence": group, "statutes": laws,
                   "catalog": [{k: v for k, v in p.items() if k != "tests"} for p in catalog]}
        if compile_contract:
            payload["compiler_authoring"] = rsi_compile_coder.AUTHORING
        if attempt:
            payload |= {"validation_errors": errors, "rejected_edits": rejected, "already_accepted": accepted}
            if compile_contract:
                payload["rejected_proposals"] = rejected_details
        rejected = []
        rejected_details = []
        try:
            answer = coder.ask(prompt, payload)
            if (not isinstance(answer, dict) or set(answer) != {"status", "reason", "policy_id", "changes"}
                    or answer["status"] not in ("proposed", "duplicate", "needs_operation", "insufficient_evidence")
                    or not rsi_policy.clean_text(answer["reason"]) or not isinstance(answer["changes"], list)
                    or (answer["status"] == "proposed") != bool(answer["changes"])
                    or (answer["status"] == "duplicate" and answer["policy_id"] not in previous_ids)
                    or (answer["status"] != "duplicate" and answer["policy_id"] is not None)):
                raise ValueError("O Coder deve indicar um desfecho válido para o grupo.")
            status, reason, duplicate = answer["status"], answer["reason"], answer["policy_id"]
        except (ValueError, TypeError) as exc:
            errors.append(str(exc))
            rejected_draft = True
            detail = {"attempt": attempt + 1, "id": None, "error": str(exc)}
            rejected_details.append(detail)
            rejection_history.append(detail)
            continue
        for index, draft in enumerate(answer["changes"], 1):
            draft_policy = draft.get("policy") if isinstance(draft, dict) else None
            identity = draft_policy.get("id") if isinstance(draft_policy, dict) else None
            try:
                note = None
                edit = draft
                if author_scope and isinstance(edit, dict):
                    note = edit.get("scope_note")
                    edit = {k: v for k, v in edit.items() if k != "scope_note"}
                if compile_contract:
                    edit = rsi_compile_coder.normalize(edit)
                item = edit["policy"]
                identity = rsi_policy.policy_id(item["id"])
                trials = [entry["scope_trial"] for entry in group["verified_repairs"].values() if entry.get("scope_trial")]
                if mode == "extract_guide":
                    narratives = {" ".join(case["text"].split()).casefold() for case in group["verified_repairs"].values()}
                    if any(" ".join(example["text"].split()).casefold() in narratives for example in item["tests"]):
                        raise ValueError("Use exemplos sintéticos no guia, sem copiar os relatos do treino.")
                if any(identity == old["policy"]["id"] for old in accepted):
                    raise ValueError("Política repetida no mesmo grupo.")
                known = rsi_credit.catalog_items(config)
                updated = rsi_adaptive.apply_edit(config, edit, key, mode)
                item = updated["guidance" if mode == "extract_guide" else "blocks"][-1]
                match = next((p["id"] for _, p in known.values() if p["stage"] == item["stage"]
                              and p["when"] == item["when"] and p["action"] == item["action"]), None)
                if match is not None:
                    duplicate = match
                    continue
                assessment = rsi_compile_coder.scope_assessment(item, group["scope_options"], note, reason) if author_scope else None
                if trials and len(trials) == len(group["verified_repairs"]) and identity not in {
                        trial["policy_id"] for trial in trials}:
                    if not (assessment and assessment["kind"] == "sister" and any(
                            trial["trial"] == "allow_scope" for trial in trials)):
                        raise ValueError("Revise o ID existente ou justifique uma fórmula irmã após um teste de ampliação.")
                if compile_contract:
                    checks[identity] = rsi_compile_coder.source_checks(item, group["verified_repairs"])
                if assessment is not None:
                    assessment["related_policy_ids"] = sorted({trial["policy_id"] for trial in trials} - {identity})
                    scopes[identity] = assessment
                config = updated
                accepted.append(edit | {"policy": item})
                catalog = [p for _, p in rsi_credit.catalog_items(config).values() if rsi_adaptive.mode_for(p) == mode]
                previous_ids = {p["id"] for p in catalog}
            except (ValueError, TypeError, KeyError, OverflowError, RecursionError) as exc:
                errors.append(str(exc))
                rejected.append(draft)
                rejected_draft = True
                detail = {"attempt": attempt + 1, "index": index, "id": identity, "error": str(exc), "edit": draft}
                rejected_details.append(detail)
                rejection_history.append(detail)
        if not rejected:
            break
    status = ("proposed" if accepted else "duplicate" if duplicate else "invalid"
              if status == "proposed" or (compile_contract and rejected_draft) else status)
    decision = {"mode": mode, "changes": accepted, "status": status, "reason": reason, "errors": errors,
                "policy_id": duplicate if status == "duplicate" else None}
    if compile_contract:
        decision |= {"source_checks": checks, "rejected_proposals": rejection_history}
    if author_scope:
        for identity, assessment in scopes.items():
            assessment["related_policy_ids"] = sorted(set(assessment["related_policy_ids"]) | (scopes.keys() - {identity}))
        decision |= {"scope_options": group["scope_options"], "scope_assessments": scopes}
    return config, decision


def adaptive_proposal(folder, source, batch, labels, pair_ids, laws, clients, config, memory, review_budget,
                      pairs_by_reference):
    """Checkpoint review, aggregation and each individual Coder decision."""
    revision = folder / "revision.json"
    if revision.exists():
        saved = load(revision)
        memory["versions"].update(saved["versions"])
        return rsi_adaptive.validate_config(saved["config"])
    evaluation = load(source / "evaluation.json")
    catalog = rsi_credit.catalog_items(evaluation["config"])
    case_map = {}
    for position, (case, status) in enumerate(zip(batch, evaluation["outcomes"], strict=True), 1):
        refs = sorted(rsi_policy.cited_sections(case["hypothesis"]))
        prediction = load(source / "predictions" / (case["id"] + ".json"))
        case_map[position] = case | {"position": position, "sections": refs, "status": status, "prediction": prediction,
                                     "families": {ref.split("(", 1)[0] for ref in refs}, "pair": pair_ids[case["id"]],
                                     "label": labels[case["id"]], "policy_observations": policy_observations(prediction, catalog)}
    repair_path = folder / "repairs.json"
    if not repair_path.is_file():
        policy_feedback, trials = adaptive_scope_trials(list(case_map.values()), evaluation["config"],
                                                        evaluation["blocked"], memory, clients, laws)
        fixed = {int(key[1:-1]) for key in policy_feedback}
        print(f"  Revisão | {len(fixed)} falhas resolvidas com políticas existentes | orçamento {review_budget}", flush=True)

        def progress(attempt, position, status):
            print(f"    Reparo {attempt:02d}/{review_budget} | caso {position:02d} | {status}", flush=True)

        feedback, audit = rsi_repair.review_batch(clients["reviewer"], laws,
            [case for position, case in case_map.items() if position not in fixed], review_budget, progress=progress)
        for item in feedback.values():
            item["mode"] = rsi_adaptive.classify(item)
        write(repair_path, {"feedback": feedback | policy_feedback, "audit": audit, "policy_trials": trials})
    repair = load(repair_path)
    feedback = repair["feedback"]
    groups_path = folder / "groups.json"
    if not groups_path.is_file():
        findings, errors = {}, {}
        for mode in rsi_adaptive.MODES:
            relevant = {key: item for key, item in feedback.items() if item["mode"] == mode}
            if not relevant:
                continue
            prompt = rsi_credit.AGGREGATE + """
All evidence is verified on failed cases. Group by mechanism, not by
provision. Keep existing policy IDs when the evidence is a scope trial. In
conditions state what can vary, what must stay true, observed provisions and
which parts of the legal family could share the repair.
Preserve the complete verified sequence, including any edits to the other stage."""
            groups, errors[mode] = request_review(clients["aggregator"], prompt, {"mode": mode, "feedback": relevant},
                                                 lambda reply: rsi_credit.consolidate(reply, relevant), repair=True)
            counted = {key for item in groups.values() for key in item["evidence"]}
            findings.update({f"{mode}-{key}": item | {"mode": mode} for key, item in groups.items()})
            for key, item in relevant.items():
                if key not in counted:
                    findings[f"{mode}-{key}"] = {"mode": mode, "stage": item["stage"], "intervention": item["finding"],
                        "conditions": item["conditions"], "evidence": [key], "support_pairs": 1,
                        "provisions": item["sections"], "legal_basis": [item["basis"]] if item["basis"] else []}
        write(groups_path, {"groups": findings, "errors": errors})
    groups = load(groups_path)
    decisions, changes, versions = {}, [], {}
    for index, (key, group) in enumerate(groups["groups"].items(), 1):
        path = folder / "coder" / (key + ".json")
        mode = group["mode"]
        source_pairs = {feedback[ref]["pair"] for ref in group["evidence"]}
        previous = rsi_credit.catalog_items(config)
        if path.is_file():
            decision = load(path)
            for edit in decision["changes"]:
                config = rsi_adaptive.apply_edit(config, edit, key, mode)
        else:
            examples = {}
            for ref in group["evidence"]:
                item = feedback[ref]
                case = case_map[int(ref[1:-1])]
                evidence = item["evidence"]
                kept = [step for step in evidence["attempts"] if step.get("kept")]
                examples[ref] = {"hypothesis": case["hypothesis"], "text": case["text"],
                                 "basis": item["basis"], "conditions": item["conditions"], "sections": item["sections"],
                                 "before": evidence["before"], "after": evidence["after"],
                                 "scope_trial": evidence.get("scope_trial"),
                                 "sequence": kept}
                if mode == "compile_contract" and kept:
                    examples[ref]["compiler_programs"] = rsi_compile_coder.repair_programs(case, kept, laws)
            request = group | {"verified_repairs": examples}
            if mode != "extract_guide":
                request["scope_options"] = rsi_compile_coder.scope_options(examples, pairs_by_reference, source_pairs)
            config, decision = adaptive_code_group(clients["coder-" + mode], key, request, laws, config, mode)
            write(path, decision)
        current = rsi_credit.catalog_items(config)
        for edit in decision["changes"]:
            identity = edit["policy"]["id"]
            key_name = ("block:" if edit["policy"]["stage"] == "compile" else "guidance:") + identity
            parent = previous.get(key_name)
            parent = key_name + "@" + rsi_credit.policy_version(parent[1]) if parent else None
            stamp = rsi_adaptive.remember(memory, current[key_name][1], "", parent, group=key,
                                          source_pairs=source_pairs,
                                          scope_assessment=decision.get("scope_assessments", {}).get(identity))
            versions[stamp] = memory["versions"][stamp]
        decisions[key] = decision
        changes.extend(decision["changes"])
        print(f"  Coder {index:02d}/{len(groups['groups'])} | {mode} | {decision['status']}"
              f" | {len(decision['changes'])} edições", flush=True)
    write(revision, {"config": config, "changes": changes, "versions": versions, "coder_groups": decisions,
                     "aggregated": groups["groups"], "aggregation_errors": groups["errors"]})
    return config


def is_regression(before, after, weights):
    return any(rsi_adaptive.regression_rank({
        "before": before, "after": after, "score": Fraction(str(weights[after])) - Fraction(str(weights[before])),
    }))


def adaptive_credit(guided, case, result, label, pair, laws, memory, weights, *, targets=None):
    rsi_adaptive.track_opportunities(memory, guided.config, case, result)
    receipts = rsi_adaptive.applications(result)
    after = outcome(result, label)
    data = context(case, laws)
    refs = rsi_policy.cited_sections(case["hypothesis"])
    values = rsi_deterministic.claim_facts(case["hypothesis"])
    if receipts:
        original = rsi_credit.outcome(result["credit_comparisons"][0]["before"], label)
        joint = False
        for item in receipts:
            identity = rsi_adaptive.token(item)
            targeted = targets is None or identity in targets
            if not targeted and after == "correct":
                continue
            alternative = guided.predict(data, disabled={identity})
            if not same_other_applications(result, alternative, item["id"]):
                joint |= targeted or is_regression(original, after, weights)
                continue
            before = outcome(alternative, label)
            regression = is_regression(before, after, weights)
            if not targeted and not regression:
                continue
            version = memory["versions"][identity]
            parent_token = version["parent"]
            if parent_token is not None:
                parent = memory["versions"][parent_token]["policy"]
                prior = rsi_adaptive.stage_receipt(parent, case["hypothesis"])
                if (rsi_adaptive.same_behavior(version["policy"], parent)
                        and rsi_adaptive.allowed(parent["when"], case["hypothesis"], values)):
                    # An unchanged repair earns expansion credit only in newly covered cases.
                    rsi_adaptive.observe(memory, case["id"], pair, before, after, [prior], weights)
                    if not regression:
                        continue
            rsi_adaptive.observe(memory, case["id"], pair, before, after, [item], weights)
        if joint:
            rsi_adaptive.observe(memory, case["id"], pair, original, after, receipts, weights, kind="joints")
    for _, item in rsi_credit.catalog_items(guided.config).values():
        if item["stage"] != "compile":
            continue
        excluded = [scope for scope in item["when"].get("exclude_sections", [])
                    if any(rsi_adaptive.under(ref, scope) for ref in refs)]
        if not excluded:
            continue
        receipt = rsi_adaptive.stage_receipt(item, case["hypothesis"])
        identity = rsi_adaptive.token(receipt)
        if targets is not None and identity not in targets:
            continue
        parent = memory["versions"][identity]["parent"]
        if parent is None:
            continue
        prior = memory["versions"][parent]["policy"]
        if not rsi_adaptive.allowed(prior["when"], case["hypothesis"], values):
            continue
        config = guided.config | {"blocks": [prior, *(p for p in guided.config["blocks"] if p["id"] != item["id"])]}
        alternative = rsi_adaptive.GuidedModel(guided.inference, config, eligibility=guided.eligibility,
                                               blocked=guided.blocked, measure=False).predict(data, force=parent)
        if (parent in {rsi_adaptive.token(hit) for hit in rsi_adaptive.applications(alternative)}
                and same_other_applications(result, alternative, receipt["id"])):
            for section in excluded:
                rsi_adaptive.observe(memory, case["id"], pair, outcome(alternative, label), after,
                                     [receipt], weights, kind="exclusions", excluded=section)


def finalize_adaptive(folder, manifest, batches, index, clients, config, memory, labels, pair_ids, laws, weights):
    path = folder / "final.json"
    if path.is_file():
        if load(path)["manifest"] != fingerprint(manifest):
            raise ValueError("A versão final diverge do manifesto de treino.")
        print(f"Versão final congelada em {path}", flush=True)
        return
    candidate_dir = folder / "train" / "final-validation"
    scored = rsi_adaptive.evidence(memory)
    excluded = rsi_adaptive.evidence(memory, "exclusions")
    latest = {key + "@" + rsi_credit.policy_version(item): item
              for key, (_, item) in rsi_credit.catalog_items(config).items()}
    prepared = {}
    for previous in sorted(folder.glob("train/round-*/predictions/*.json")):
        prepared[previous.stem] = previous

    pool = []
    for batch_index, batch in enumerate(batches):
        if batch_index == index:
            continue
        for case in batch:
            key, question = case["id"], case["hypothesis"]
            values = rsi_deterministic.claim_facts(question)
            refs = rsi_policy.cited_sections(question)
            prediction = load(prepared[key]) if key in prepared else {}
            variables = prediction.get("program", {}).get("variables", {})
            matches = set()
            for identity, policy in latest.items():
                branch = rsi_adaptive.branch(policy, question)
                row = scored.get((identity, branch, ()), {})
                if policy["stage"] == "compile":
                    regions = {scope for scope in policy["when"].get("exclude_sections", [])
                               if any(rsi_adaptive.under(ref, scope) for ref in refs)}
                    if any(len(excluded.get((identity, scope, ()), {}).get("independent_pairs", ()))
                           < manifest["min_credit_pairs"] for scope in regions):
                        matches.add((identity, branch))
                elif prediction and not any(spec["type"] == policy["when"]["type"] for spec in variables.values()):
                    continue
                if not row.get("independent_gained") and rsi_adaptive.allowed(policy["when"], question, values):
                    matches.add((identity, branch))
            if matches:
                independent = sum(pair_ids[key] not in memory["versions"][identity]["source_pairs"] for identity, _ in matches)
                pool.append((case, matches, independent))
    sample, coverage = [], Counter()
    limit = manifest["final_validation_size"]
    while pool and (not limit or len(sample) < limit):
        best = min(range(len(pool)), key=lambda i: (min(coverage[k] for k in pool[i][1]), -pool[i][2]))
        case, matches, _ = pool.pop(best)
        sample.append((case, {identity for identity, _ in matches}))
        coverage.update(matches)
    blocked = rsi_adaptive.suspended(memory)
    guided = rsi_adaptive.GuidedModel(clients["inference"], config, blocked=blocked, eligibility=clients["eligibility"])
    print(f"Validação final | {len(sample)} casos de treino para políticas sem avaliação suficiente", flush=True)
    for position, (case, targets) in enumerate(sample, 1):
        result = predict_case(candidate_dir / "predictions", guided, case, laws)
        key = case["id"]
        adaptive_credit(guided, case, result, labels[key], pair_ids[key], laws, memory, weights, targets=targets)
        print(f"  Validação {position:02d}/{len(sample)} | {len(targets)} políticas em avaliação", flush=True)
    active, routing, decisions = rsi_adaptive.freeze(config, memory, min_exclusion_pairs=manifest["min_credit_pairs"])
    reports = {}
    for group in ("events", "joints", "exclusions"):
        reports[group] = [{"policy": identity, "branch": branch, "partners": partners} |
                          {key: sorted(value) if isinstance(value, set) else value for key, value in row.items()}
                          for (identity, branch, partners), row in rsi_adaptive.evidence(memory, group).items()]
    write(candidate_dir / "report.json", {"cases": [case["id"] for case, _ in sample], "decisions": decisions, "credit": reports})
    write(folder / "credit.json", memory | {"summary": reports})
    write(path, {"version": manifest["evaluations"], "config": active, "routing": routing, "policy_decisions": decisions,
                 "pending": [item for item in decisions if item["status"] != "active"],
                 "manifest": fingerprint(manifest)})
    print(f"Versão final congelada em {path} | {sum(map(len, active.values()))} políticas ativas", flush=True)


def train_adaptive(args):
    pairs, labels = training_pairs(public_cases("train", 176))
    batches = rotation_batches(pairs, args.batches, args.seed)
    pair_ids = {case["id"]: number for number, pair in enumerate(pairs, 1) for case in pair}
    pairs_by_reference = {}
    for batch in batches:
        for case in batch:
            for ref in rsi_policy.cited_sections(case["hypothesis"]):
                pairs_by_reference.setdefault(ref, set()).add(pair_ids[case["id"]])
    laws = load(PUBLIC / "statutes.json")
    models = {"inference": args.inference_model, "reviewer": args.reviewer_model, "coder": args.coder_model,
              "aggregator": args.aggregator_model or args.reviewer_model,
              "eligibility": args.eligibility_model or args.inference_model}
    for mode in rsi_adaptive.MODES:
        models["coder-" + mode] = getattr(args, "coder_" + mode + "_model", None) or args.coder_model
    weights = {"correct": args.reward_correct, "wrong": args.penalty_wrong,
               "abstention": args.penalty_abstention, "error": args.penalty_error}
    manifest = {"models": models, "endpoint": Model(models["inference"]).base, "seed": args.seed,
                "engine": engine(compile_format="pseudocode", rotate=True, credit=True, repair=True, deterministic=True, adaptive=True),
                "laws": digest(laws), "cases": fingerprint(batches), "policy_protocol": POLICY_PROTOCOL,
                "rotation_protocol": ROTATION_PROTOCOL, "credit_protocol": rsi_credit.PROTOCOL,
                "credit_selection": "adaptive-branch-v2", "repair_protocol": rsi_repair.PROTOCOL,
                "review_budget": args.review_budget, "application_protocol": rsi_adaptive.PROTOCOL,
                "compiler_coder_protocol": rsi_compile_coder.PROTOCOL,
                "compile_format": "pseudocode", "evaluations": args.evaluations,
                "batches": [[case["id"] for case in batch] for batch in batches], "weights": weights,
                "min_credit_pairs": args.min_credit_pairs, "final_validation_size": args.final_validation_size}
    folder = args.run_dir or ROOT / "results" / ("rsi-adaptativo-" + fingerprint(manifest)[:12])
    clients = {role: Model(name, cache_dir=folder / "cache/train" / role) for role, name in models.items()}
    config, memory, source = rsi_blocks.EMPTY, rsi_adaptive.empty_memory(), None
    with lock(folder):
        manifest = training_manifest(folder, manifest)
        print(f"RSI por escopo em {folder} | lotes {[len(batch) for batch in batches]}", flush=True)
        for number in range(1, args.evaluations + 1):
            index = (number - 1) % len(batches)
            batch = batches[index]
            prefix = f"Rodada {number:02d}/{args.evaluations} | lote {index + 1}/{len(batches)}"
            current = folder / "train" / f"round-{number:02d}"
            path = current / "update.json"
            if path.exists():
                saved = load(path)
                config, memory, source = rsi_adaptive.validate_config(saved["config"]), saved["memory"], current
                print_metrics(prefix + " retomada", saved["metrics"])
                continue
            print(prefix, flush=True)
            if source is not None:
                config = adaptive_proposal(current, source, batches[(index - 1) % len(batches)], labels, pair_ids, laws,
                                           clients, config, memory, args.review_budget, pairs_by_reference)
            blocked = rsi_adaptive.suspended(memory)
            guided = rsi_adaptive.GuidedModel(clients["inference"], config, blocked=blocked, eligibility=clients["eligibility"])
            outcomes, uses, coverage = [], Counter(), {}
            for position, case in enumerate(batch, 1):
                result = predict_case(current / "predictions", guided, case, laws)
                outcomes.append(outcome(result, labels[case["id"]]))
                adaptive_credit(guided, case, result, labels[case["id"]], pair_ids[case["id"]], laws, memory, weights)
                policy_coverage(result, coverage)
                uses.update(item["id"] for item in rsi_adaptive.applications(result))
                print(f"  Inferência {position:02d}/{len(batch)} | políticas aplicadas {len(rsi_adaptive.applications(result))}", flush=True)
            stats = metrics(outcomes)
            write(current / "evaluation.json", {"config": config, "blocked": blocked, "outcomes": outcomes, "metrics": stats,
                                                "policy_uses": dict(uses), "coverage": coverage})
            write(path, {"batch": index + 1, "config": config, "memory": memory, "metrics": stats})
            print_metrics(prefix, stats)
            print(f"  Aplicações {uses.total()} | comparações individuais {len(memory['events'])}"
                  f" | conjuntas {len(memory['joints'])}", flush=True)
            source = current
        finalize_adaptive(folder, manifest, batches, index, clients, config, memory, labels, pair_ids, laws, weights)


def train_policy_workflow(args):
    if args.run_dir is not None and (args.run_dir / "manifest.json").is_file():
        protocol = load(args.run_dir / "manifest.json").get("application_protocol")
        if protocol == rsi_deterministic.PROTOCOL:
            return train_credit(args)
    return train_adaptive(args)


def train(args):
    cases = public_cases("train", 176)
    pairs, labels = training_pairs(cases)
    random.Random(args.seed).shuffle(pairs)
    cases = [case for pair in pairs for case in pair]
    split_at = len(cases) - args.validation_size
    reviewed, validation = cases[:split_at], cases[split_at:]
    batches = [reviewed[start:start + args.batch_size] for start in range(0, len(reviewed), args.batch_size)]
    laws = load(PUBLIC / "statutes.json")
    models = {"inference": args.inference_model, "reviewer": args.reviewer_model, "coder": args.coder_model}
    saved_path = args.run_dir / "manifest.json" if args.run_dir else None
    saved_manifest = load(saved_path) if saved_path is not None and saved_path.is_file() else None
    learn_templates = getattr(args, "learn_templates", None)
    if learn_templates is None:
        learn_templates = bool(saved_manifest and saved_manifest.get("template_protocol") == TEMPLATE_PROTOCOL)
    guard_pairs = getattr(args, "guard_pairs", None)
    if guard_pairs is None:
        guard_pairs = (saved_manifest or {}).get("guard_pairs", 4)
    compile_format = args.compile_format
    if compile_format is None:
        compile_format = saved_manifest.get("compile_format") if saved_manifest is not None else (
            "pseudocode" if learn_templates else "json")
    if compile_format is not None and compile_format not in rsi_compile.PROMPTS:
        raise ValueError(f"Formato de compilação desconhecido: {compile_format}")
    if learn_templates and (compile_format is None or type(guard_pairs) is not int or guard_pairs < 1):
        raise ValueError("O treino de moldes exige um formato de compilação e pelo menos um par de controle.")
    manifest = {
        "models": models, "endpoint": Model(models["inference"]).base, "seed": args.seed,
        "engine": engine(compile_format=compile_format, learn_templates=learn_templates),
        "laws": digest(laws), "cases": fingerprint(cases),
        "policy_protocol": POLICY_PROTOCOL, "validation_ids": [case["id"] for case in validation],
        "batch_size": args.batch_size, "min_accuracy_percent": args.min_accuracy, "max_attempts": args.max_attempts,
        "batches": [[case["id"] for case in batch] for batch in batches],
    }
    if compile_format is not None:
        manifest["compile_format"] = compile_format
    if learn_templates:
        manifest.update(template_protocol=TEMPLATE_PROTOCOL, guard_pairs=guard_pairs)
    folder = args.run_dir or ROOT / "results" / ("rsi-" + fingerprint(manifest)[:12])
    clients = {role: Model(name, cache_dir=folder / "cache/train" / role) for role, name in models.items()}
    config = EMPTY_CONFIG | {"templates": []} if learn_templates else EMPTY_CONFIG
    validate = rsi_templates.validate_config if learn_templates else rsi_policy.validate_config
    history = []
    with lock(folder):
        manifest = training_manifest(folder, manifest)
        reserve = f" | validação {len(validation)} casos" if validation else ""
        print(f"Treino em {folder} | lotes {[len(batch) for batch in batches]} | semente {args.seed}{reserve}", flush=True)
        print(f"Inferência {models['inference']} | revisor {models['reviewer']} | coder {models['coder']}", flush=True)
        if compile_format is not None:
            print(f"Formato de compilação {compile_format} | validação antes da extração", flush=True)
        if learn_templates:
            print(f"Aprendizado de moldes | até {guard_pairs} pares de controle de lotes anteriores", flush=True)
        print(f"Tamanho do lote {args.batch_size} | meta {args.min_accuracy:g}% | "
              f"até {args.max_attempts} tentativas por lote", flush=True)
        for number, batch in enumerate(batches, 1):
            prefix = f"Lote {number:02d}/{len(batches)}"
            batch_folder = folder / "train" / f"batch-{number:02d}"
            checkpoint = batch_folder / "update.json"
            if checkpoint.exists():
                saved = load(checkpoint)
                config = validate(saved["config"])
                print_metrics(prefix + " retomado", saved["metrics"])
            else:
                local_best = train_batch(batch_folder, clients, batch, labels, laws, config, args, prefix,
                                         compile_format=compile_format, history=history, guard_pairs=guard_pairs)
                selected = promote(batch_folder, folder / "validation", clients["inference"], validation,
                                   labels, laws, config, local_best, compile_format=compile_format)
                write(checkpoint, selected)
                config = selected["config"]
                reason = "meta atingida" if selected["stop_reason"] == "target" else "limite de tentativas atingido"
                decision = "candidata promovida" if selected["promoted"] else "versão de entrada mantida"
                print_metrics(f"{prefix} encerrado ({reason}) | {decision} | tentativa "
                              f"{selected['selected_attempt']}/{selected['attempts']}", selected["metrics"])
            if learn_templates:
                history.extend(zip(batch[::2], batch[1::2], strict=True))

        path = folder / "final.json"
        write(path, {"version": len(batches), "config": config, "manifest": fingerprint(manifest)})
        print(f"Versão final congelada em {path}", flush=True)


def test_version(folder, manifest, checkpoint, *, include_pending=False):
    rotate = manifest.get("rotation_protocol") == ROTATION_PROTOCOL
    final_version = manifest["evaluations"] if rotate else len(manifest["batches"])
    adaptive = manifest.get("application_protocol") in (rsi_adaptive.PROTOCOL, rsi_adaptive.LEGACY_PROTOCOL)
    if include_pending and not adaptive:
        raise ValueError("--include-pending requer um catálogo de treino adaptativo.")
    suffix = "-with-pending" if include_pending else ""
    if checkpoint is not None:
        if not 0 <= checkpoint <= final_version:
            raise ValueError("--checkpoint fora do intervalo de versões desta rodada.")
        config = EMPTY_CONFIG | {"templates": []} if manifest.get("template_protocol") == TEMPLATE_PROTOCOL else EMPTY_CONFIG
        if rotate:
            config = rsi_blocks.EMPTY
        routing, decisions = {}, []
        if checkpoint > 0:
            prefix = "round" if rotate else "batch"
            path = folder / "train" / f"{prefix}-{checkpoint:02d}" / "update.json"
            if not path.is_file():
                raise ValueError(f"A versão {checkpoint} ainda não tem uma atualização salva.")
            saved = load(path)
            config = saved["config"]
            if adaptive:
                config, routing, decisions = rsi_adaptive.freeze(config, saved["memory"],
                    min_exclusion_pairs=manifest["min_credit_pairs"],
                    strict_losses=manifest["application_protocol"] == rsi_adaptive.PROTOCOL)
        version = {"version": checkpoint, "config": config, "manifest": fingerprint(manifest)}
        if routing:
            version["routing"] = routing
        if include_pending:
            version["policy_decisions"] = decisions
        return version, f"test-checkpoint-{checkpoint:02d}{suffix}"

    path = folder / "final.json"
    if not path.is_file():
        raise ValueError("O teste exige o final.json de um treino completo.")
    final = load(path)
    if final["version"] != final_version or final["manifest"] != fingerprint(manifest):
        raise ValueError("A versão final diverge do manifesto de treino.")
    return final, "test" + suffix


def evaluate(args):
    folder = args.run_dir
    manifest_path = folder / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"Manifesto de treino ausente em {folder}.")
    manifest = load(manifest_path)
    protocol = manifest.get("policy_protocol")
    if protocol not in (None, POLICY_PROTOCOL):
        raise ValueError(f"Protocolo de políticas desconhecido: {protocol}")
    scoped = protocol == POLICY_PROTOCOL
    template_protocol = manifest.get("template_protocol")
    learn_templates = template_protocol == TEMPLATE_PROTOCOL
    if template_protocol is not None and (not scoped or not learn_templates):
        raise ValueError(f"Protocolo de moldes incompatível com o manifesto: {template_protocol}")
    rotation_protocol = manifest.get("rotation_protocol")
    rotate = rotation_protocol == ROTATION_PROTOCOL
    if rotation_protocol is not None and (not scoped or learn_templates or not rotate):
        raise ValueError(f"Protocolo de rotação incompatível com o manifesto: {rotation_protocol}")
    credit_protocol = manifest.get("credit_protocol")
    credit = credit_protocol == rsi_credit.PROTOCOL
    if credit_protocol is not None and (not rotate or not credit):
        raise ValueError(f"Protocolo de crédito incompatível com o manifesto: {credit_protocol}")
    repair_protocol = manifest.get("repair_protocol")
    repair = repair_protocol == rsi_repair.PROTOCOL
    if repair_protocol is not None and (not credit or not repair):
        raise ValueError(f"Protocolo de reparo incompatível com o manifesto: {repair_protocol}")
    application_protocol = manifest.get("application_protocol")
    adaptive = application_protocol in (rsi_adaptive.PROTOCOL, rsi_adaptive.LEGACY_PROTOCOL)
    legacy_deterministic = application_protocol == rsi_deterministic.LEGACY_PROTOCOL
    deterministic = adaptive or legacy_deterministic or application_protocol == rsi_deterministic.PROTOCOL
    if application_protocol is not None and (not repair or not deterministic):
        raise ValueError(f"Protocolo de aplicação incompatível com o manifesto: {application_protocol}")
    compile_format = manifest.get("compile_format")
    if compile_format is not None and (not scoped or compile_format not in rsi_compile.PROMPTS):
        raise ValueError(f"Formato de compilação incompatível com o manifesto: {compile_format}")
    if learn_templates and compile_format is None:
        raise ValueError("O manifesto do catálogo deve fixar o formato de compilação.")
    if rotate and compile_format != "pseudocode":
        raise ValueError("O manifesto da rotação deve fixar pseudocode como formato de compilação.")
    include_pending = getattr(args, "include_pending", False)
    version, test_name = test_version(folder, manifest, args.checkpoint, include_pending=include_pending)
    validator = rsi_templates.validate_config if learn_templates else (rsi_policy.validate_config if scoped else validate_config)
    if rotate:
        validator = rsi_adaptive.validate_config if adaptive else (
            rsi_deterministic.validate_config if deterministic else rsi_blocks.validate_config)
    config = validator(version["config"])
    cache_folder = folder / "cache" / test_name.removesuffix("-with-pending")
    model = Model(manifest["models"]["inference"], cache_dir=cache_folder)
    laws = load(PUBLIC / "statutes.json")
    if (model.base != manifest["endpoint"]
            or not same_inference(manifest["engine"], scoped=scoped, compile_format=compile_format,
                                  learn_templates=learn_templates, rotate=rotate, credit=credit, repair=repair,
                                  deterministic=deterministic, legacy_deterministic=legacy_deterministic, adaptive=adaptive)
            or digest(laws) != manifest["laws"]):
        raise ValueError("Endpoint, legislação ou código diverge da versão de treino congelada.")
    cases = public_cases("test", 100)
    train_ids = {key for batch in manifest["batches"] for key in batch}
    train_ids.update(manifest.get("validation_ids", ()))
    if any(case["id"] in train_ids for case in cases):
        raise ValueError("Há IDs em comum entre treino e teste.")

    test_folder = folder / test_name
    with lock(cache_folder), lock(test_folder):
        test_manifest = {"version": fingerprint(version), "cases": fingerprint(cases), "model": model.name, "endpoint": model.base}
        if adaptive:
            catalog, routing, pending = rsi_adaptive.test_catalog(config, version, include_pending=include_pending)
            if include_pending or application_protocol == rsi_adaptive.PROTOCOL:
                routes = routing.get("routes")
                active = sorted(rsi_adaptive.token(rsi_adaptive.stage_receipt(item, ""))
                                for items in catalog.values() for item in items) if routes is None else sorted(routes)
                test_manifest |= {"include_pending": include_pending, "active_versions": active,
                                  "pending_versions": pending}
        pin(test_folder / "manifest.json", test_manifest)
        if deterministic:
            eligibility = None if legacy_deterministic else Model(manifest["models"]["eligibility"],
                                                                  cache_dir=cache_folder / "eligibility")
            if adaptive:
                guided = rsi_adaptive.GuidedModel(model, catalog, measure=False, eligibility=eligibility, pending=pending,
                    routes=routing.get("routes"), vetoes=routing.get("vetoes"), blocked=routing.get("blocked"),
                    requirements=routing.get("requirements"), granular=application_protocol == rsi_adaptive.PROTOCOL)
            else:
                guided = rsi_deterministic.GuidedModel(model, config, measure=False, eligibility=eligibility)
        elif credit:
            clients = {"inference": model}
            for role in ("retrieval", "stage_reviewer"):
                clients[role] = Model(manifest["models"][role], cache_dir=folder / "cache" / test_name / role)
            if repair:
                guided = rsi_repair.StageGuidedModel(clients, config, manifest["candidate_limits"], measure=False)
            else:
                guided = rsi_credit.GuidedModel(clients, config, manifest["max_candidates"], measure=False)
        elif rotate:
            guided = BlockGuidedModel(model, config)
        elif learn_templates:
            guided = TemplateGuidedModel(model, config, compile_format)
        elif compile_format is None:
            guided = (ScopedGuidedModel if scoped else GuidedModel)(model, config)
        else:
            guided = ValidatedGuidedModel(model, config, compile_format)
        results = []
        mode = " | ativas + pendentes" if include_pending else ""
        print(f"Teste oficial | versão {version['version']:02d} | modelo {model.name}{mode}", flush=True)
        for index, case in enumerate(cases, 1):
            results.append(predict_case(test_folder / "predictions", guided, case, laws))
            print(f"  Teste {index:03d}/{len(cases)} concluído", flush=True)

        # The holdout labels are opened only after all inference is on disk.
        gold = load(PRIVATE / "gold.json")
        stats = metrics([outcome(result, gold[case["id"]]["label"])
                         for case, result in zip(cases, results, strict=True)])
        if learn_templates:
            repairs = sum(bool(result.get("compile_errors")) for result in results)
            failures = sum(len(result.get("compile_errors", ())) == 2 for result in results)
            uses = sum(result["template_id"] is not None for result in results)
            stats.update(template_uses=uses, compile_requests=len(results) - uses + repairs,
                         compile_repairs=repairs, compile_failures=failures)
        if rotate:
            stats.update(block_uses=sum(bool(result["block_ids"]) for result in results),
                         block_hits=dict(Counter(key for result in results for key in result["block_ids"])),
                         compile_repairs=sum(bool(result["compile_errors"]) for result in results),
                         compile_failures=sum(len(result["compile_errors"]) == 2 for result in results))
        if credit:
            uses = Counter(item["id"] for result in results for stage in result["stages"].values() for item in stage["applied"])
            stats.update(policy_uses=dict(uses), cases_with_policy=sum(
                any(stage["applied"] for stage in result["stages"].values()) for result in results))
        if adaptive:
            breakdown = {"active": Counter(), "pending": Counter()}
            cases_with_pending = 0
            for result in results:
                applied = rsi_adaptive.applications(result)
                for item in applied:
                    breakdown[item.get("policy_state", "active")][item["id"]] += 1
                cases_with_pending += any(item.get("policy_state") == "pending" for item in applied)
            stats.update(include_pending=include_pending, active_policy_uses=dict(breakdown["active"]),
                         pending_policy_uses=dict(breakdown["pending"]), cases_with_pending_policy=cases_with_pending)
        if deterministic:
            stats["extract_repairs"] = sum(bool(result["stages"]["extract"].get("retry")) for result in results)
        write(test_folder / "metrics.json", stats)
        print_metrics("Teste oficial", stats)
        print(test_folder / "metrics.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--run-dir", type=Path, help="Pasta desta execução; omita para gerar pelo manifesto")
    shared.add_argument("--seed", type=int, default=2026)
    shared.add_argument("--inference-model", default="gpt-6-luna")
    shared.add_argument("--reviewer-model", default="gpt-6.2-sol")
    shared.add_argument("--coder-model", default="gpt-6.2-sol")
    cycle = argparse.ArgumentParser(add_help=False)
    cycle.add_argument("--batches", type=int, default=3, help="Quantidade de lotes do treino oficial (padrão 3)")
    cycle.add_argument("--evaluations", type=int, default=4,
                       help="Rodadas totais da rotação, incluindo a rodada inicial (padrão 4)")
    credited = commands.add_parser("train", parents=[shared, cycle], help="Aprender e avaliar crédito por política")
    rotating = commands.add_parser("train-rotation", parents=[shared, cycle], help="Comparar versões completas no lote seguinte")
    credited.add_argument("--reward-correct", type=float, default=rsi_credit.DEFAULT_WEIGHTS["correct"])
    credited.add_argument("--penalty-wrong", type=float, default=rsi_credit.DEFAULT_WEIGHTS["wrong"])
    credited.add_argument("--penalty-abstention", type=float, default=rsi_credit.DEFAULT_WEIGHTS["abstention"])
    credited.add_argument("--penalty-error", type=float, default=rsi_credit.DEFAULT_WEIGHTS["error"])
    credited.add_argument("--review-budget", type=int, default=60, help="Tentativas do revisor por lote de origem (padrão 60)")
    credited.add_argument("--min-credit-pairs", type=int, default=3,
                          help="Pares independentes exigidos para confirmar uma exclusão de seção no catálogo adaptativo")
    credited.add_argument("--aggregator-model", help="Modelo do agregador; usa o modelo do revisor por padrão")
    credited.add_argument("--eligibility-model", help="Modelo de condições semânticas; usa o modelo de inferência por padrão")
    credited.add_argument("--coder-local-compile-model", help="Coder para operações locais do COMPILE")
    credited.add_argument("--coder-compile-contract-model", help="Coder para fórmulas e declarações do COMPILE")
    credited.add_argument("--coder-extract-guide-model", help="Coder para guias de segunda leitura no EXTRACT")
    credited.add_argument("--final-validation-size", type=int, default=30,
                          help="Máximo de casos de treino na validação final; 0 usa todos os restantes no escopo (padrão 30)")
    training = commands.add_parser("train-legacy", parents=[shared], help="Executar ou retomar o método anterior")
    training.add_argument("--batch-size", type=int, default=60, help="Quantidade de casos por lote (padrão 60)")
    training.add_argument("--validation-size", type=int, default=0, help="Casos de treino reservados para validação opcional (padrão 0)")
    training.add_argument("--min-accuracy", type=float, default=60.0, help="Meta percentual de acerto (padrão 60)")
    training.add_argument("--max-attempts", type=int, default=3, help="Total de avaliações por lote (padrão 3)")
    training.add_argument("--compile-format", choices=sorted(rsi_compile.PROMPTS),
                          help="Formato do COMPILE (padrão pseudocode com moldes, json nos demais treinos novos)")
    training.add_argument("--learn-templates", action="store_true", default=None,
                          help="Aprender moldes executáveis nos pares do treino oficial")
    training.add_argument("--guard-pairs", type=int, help="Pares de lotes anteriores usados em cada promoção (padrão 4)")
    testing = commands.add_parser("test", help="Avaliar os 100 casos oficiais com a versão congelada")
    testing.add_argument("--run-dir", type=Path, required=True)
    testing.add_argument("--checkpoint", type=int, help="Versão salva após esta rodada ou lote; 0 para a inicial")
    testing.add_argument("--include-pending", action=argparse.BooleanOptionalAction, default=False,
                         help="Incluir candidatas pendentes na avaliação experimental do catálogo congelado")
    args = parser.parse_args()
    if args.command in ("train", "train-rotation"):
        selected = credited if args.command == "train" else rotating
        if args.batches < 2:
            selected.error("--batches deve ser pelo menos 2 para avaliar em outro lote.")
        if args.evaluations < 1:
            selected.error("--evaluations deve ser pelo menos 1.")
    if args.command == "train":
        if args.review_budget < 1 or args.min_credit_pairs < 1:
            credited.error("O orçamento do revisor e o mínimo de pares devem ser pelo menos 1.")
        if args.final_validation_size < 0:
            credited.error("--final-validation-size deve ser maior ou igual a zero.")
        penalties = (args.penalty_wrong, args.penalty_abstention, args.penalty_error)
        if not (math.isfinite(args.reward_correct) and args.reward_correct >= 0
                and all(math.isfinite(value) and value <= 0 for value in penalties)):
            credited.error("Use recompensa finita não negativa e penalidades finitas não positivas.")
    if args.command == "train-legacy":
        if args.batch_size < 2 or args.batch_size % 2:
            training.error("--batch-size deve ser par e pelo menos 2, para preservar os pares do SARA.")
        if not 0 <= args.validation_size < 176 or args.validation_size % 2:
            training.error("--validation-size deve ser par e estar entre 0 e 174.")
        if args.max_attempts < 1:
            training.error("--max-attempts deve ser pelo menos 1.")
        if args.guard_pairs is not None and args.guard_pairs < 1:
            training.error("--guard-pairs deve ser pelo menos 1.")
        if not 0 <= args.min_accuracy <= 100:
            training.error("--min-accuracy deve ser um percentual entre 0 e 100.")
    try:
        {"train": train_policy_workflow, "train-rotation": train_rotating, "train-legacy": train, "test": evaluate}[args.command](args)
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
