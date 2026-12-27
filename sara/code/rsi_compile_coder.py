"""Authoring and validation of compiler contract edits for adaptive training."""
import re

import rsi_adaptive as adaptive
import rsi_compile
import rsi_deterministic as local
import rsi_policy
import rsi_repair


PROTOCOL = "compile-contract-authoring-v3"
CAPTURE = re.compile(r"\$([A-Za-z_][A-Za-z_0-9]*):(Bool|Int|Real)")

PROMPT = """Turn verified compiler repairs into reusable JSON policies.
Use the authoring contract and worked example supplied in compiler_authoring.
For a local repair, describe the OLD subexpression as pseudocode in action.match.
Each name in match must be declared in action.captures, with a type and form.
Write action.replacement in the same pseudocode. It can use captures, declared
fields and bound hypothesis values. Use action.declare for new factual fields
and action.redefine for a captured variable whose definition must change.
Use action.bind_claim to bind an alias to claim_amount or claim_year at runtime.
Keep the edit local. For full replacement use program_template with specific
legal scope, a complete rule, and only its factual variables in action.variables.
Put any hypothesis amount or year in bind_claim, separate from factual fields.

Copy the allowed when.claim value literally. Use "any" for ordinary legal
applicability questions. Put the meaning of the claim, the observed compiler
mistake and boundaries in when.semantic. Choose sections by mechanism; use
exclude_sections for supported exceptions. A valid predicate must be grounded in
the proposition, statute and compiler output. A compile fix can declare facts
for the extractor; a separate extraction repair does not make the compile edit
unrepresentable. Never encode the reviewed case answer or case-specific facts.

For synthetic tests, supply a complete before and after rule, declared fields
before and after, and eligible true or false. Use after null when no edit is
expected. The runner simulates eligibility in these fixtures, so omit evidence
quotes from these tests. Include a positive example and a control. Use only
synthetic hypotheses. Provide JSON according to the group reply contract."""

SCOPE_PROMPT = """
Compare the origin provisions with their siblings in the supplied statute.
Find the smallest reusable repair. Identify the operands by their roles,
preserve unrelated predicates, and propose the largest legally justified scope.
One verified repair is enough to propose a candidate for a sister provision.
Use one policy for sections that share the same action and conditions. When
the formula or required facts differ, propose a policy with its own ID for that
section in the same changes list. A sibling is a proposal for training, even
when the opportunity counts are zero. Counts are about exposure, not legality.
For each broader or sister policy add scope_note to the edit, beside op,
policy and evidence. Explain the statutory relationship, what varies and
which close cases stay out. Include two distinct positive synthetic tests
(the repair and a variant) and an inapplicable control. Use the same scope_note
to explain any omitted sister provisions that could be confused with the target.
"""

AGE = {"type": "Int", "meaning": "Taxpayer age on the reference date"}
SPOUSE_AGE = {"type": "Int", "meaning": "Spouse age on the reference date"}
EXAMPLE = {
    "id": "use-spouse-age-for-age-condition",
    "stage": "compile",
    "description": "Use the age of the person required by the hypothetical rule.",
    "when": {"sections": ["700(a)"], "claim": "any",
             "semantic": "The hypothetical claim tests the spouse's age. The compiled comparison uses the taxpayer's age."},
    "action": {"op": "edit_program", "match": "old_age >= threshold",
               "captures": {"old_age": {"type": "Int", "form": "variable"},
                            "threshold": {"type": "Int", "form": "literal"}},
               "replacement": "spouse_age >= threshold", "declare": {"spouse_age": SPOUSE_AGE},
               "redefine": {}, "bind_claim": {}},
    "tests": [
        {"hypothesis": "Section 700(a) applies to the spouse.", "variables": {"age": AGE}, "before": "age >= 50",
         "after": "spouse_age >= 50", "after_variables": {"spouse_age": SPOUSE_AGE}, "eligible": True},
        {"hypothesis": "Section 700(a) applies to the spouse.", "variables": {"age_at_date": AGE},
         "before": "age_at_date >= 55", "after": "spouse_age >= 55",
         "after_variables": {"spouse_age": SPOUSE_AGE}, "eligible": True},
        {"hypothesis": "Section 700(a) applies to the taxpayer.", "variables": {"age": AGE}, "before": "age >= 50",
         "after": None, "eligible": False},
    ],
}

AUTHORING = {
    "claim_values": sorted(local.CLAIMS), "capture_types": ["Bool", "Int", "Real"],
    "capture_forms": sorted(local.FORMS),
    "hypothesis_bindings": ["claim_amount", "claim_year"],
    "pseudocode": rsi_compile.PSEUDOCODE,
    "worked_example": EXAMPLE,
    "full_template_action": {
        "op": "program_template", "rule": "payments >= stated_total",
        "variables": {"payments": {"type": "Real", "meaning": "Qualifying payments"}},
        "bind_claim": {"stated_total": "claim_amount"},
    },
}


def scope_options(examples, pairs_by_reference, source_pairs):
    origins = {ref for example in examples.values() for ref in example["sections"]}
    options = dict.fromkeys(sorted(origins), "origin")
    for origin in sorted(origins):
        if "(" not in origin:
            continue
        parent = origin.rsplit("(", 1)[0]
        options.setdefault(parent, "ancestor")
        for ref in sorted(pairs_by_reference):
            if ref.startswith(parent + "("):
                sibling = ref[:ref.index(")", len(parent)) + 1]
                options.setdefault(sibling, "sister")
    rows = []
    for ref, relationship in options.items():
        pairs = set().union(*(ids for citation, ids in pairs_by_reference.items() if adaptive.under(citation, ref)))
        rows.append({"reference": ref, "relationship": relationship, "training_pairs": len(pairs),
                     "independent_pairs": len(pairs - source_pairs)})
    return rows


def scope_assessment(policy, options, note, group_reason):
    origins = [row["reference"] for row in options if row["relationship"] == "origin"]
    sections = [rsi_policy.normalize_reference(ref) for ref in policy["when"]["sections"]]
    kind = "origin"
    if origins and (not sections or any(not any(adaptive.under(ref, origin) for origin in origins) for ref in sections)):
        roots = {origin.split("(", 1)[0] for origin in origins}
        if any(ref.split("(", 1)[0] not in roots for ref in sections):
            raise ValueError("A variante deve pertencer à família legal de um dos reparos observados.")
        overlaps = any(adaptive.under(ref, origin) or adaptive.under(origin, ref) for ref in sections for origin in origins)
        kind = "expanded" if overlaps or not sections else "sister"
        if not rsi_policy.clean_text(note):
            raise ValueError("scope_note deve justificar a abrangência ou a política irmã.")
        examples = policy["tests"]
        positives = {(test["before"], test["after"], tuple(sorted(rsi_policy.cited_sections(test["hypothesis"]))))
                     for test in examples if test["after"] is not None}
        if len(positives) < 2 or not any(test["after"] is None for test in examples):
            raise ValueError("O escopo adicional exige dois testes positivos distintos e um controle.")
    elif note is not None and not rsi_policy.clean_text(note):
        raise ValueError("scope_note inválida.")
    return {"kind": kind, "origins": origins, "sections": sections, "reason": note or group_reason}


def pattern_from_source(action):
    captures = action.get("captures")
    if set(action) - {"match", "captures", "op", "replacement", "declare", "redefine", "bind_claim"}:
        raise ValueError("action: campos inesperados no formato match/captures.")
    if not isinstance(captures, dict):
        raise ValueError("action.captures: use um mapa de aliases para {type, form}.")
    for alias, spec in captures.items():
        if (not isinstance(spec, dict) or set(spec) != {"type", "form"}
                or spec["type"] not in ("Int", "Real", "Bool") or spec["form"] not in local.FORMS):
            raise ValueError(f"action.captures.{alias}: use type e form dos valores permitidos.")
    try:
        rule = rsi_compile.parse_pseudocode(action["match"], captures)
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError(f"action.match: {exc}") from exc
    used = adaptive.variables_in(rule)
    if not isinstance(rule, list) or used != captures.keys():
        raise ValueError("action.match: use uma subexpressão com operador e declare todas e apenas as capturas usadas.")

    def bind(node):
        if isinstance(node, list):
            return [node[0], *(bind(child) for child in node[1:])]
        return {"bind": node, **captures[node]} if isinstance(node, str) else node

    return bind(rule)


def normalize_pattern(node):
    # Prior drafts used these two unambiguous shorthands for a typed capture.
    if isinstance(node, list):
        return [node[0], *(normalize_pattern(child) for child in node[1:])] if node else node
    if isinstance(node, dict) and set(node) in ({"capture", "type"}, {"capture", "type", "form"}):
        return {"bind": node["capture"], "type": node["type"], "form": node.get("form", "any")}
    token = CAPTURE.fullmatch(node) if isinstance(node, str) else None
    if token:
        return {"bind": token[1], "type": token[2], "form": "any"}
    return node


def normalize_test(test, index):
    if not isinstance(test, dict):
        raise ValueError(f"tests[{index}]: use um objeto.")
    if "eligible" in test:
        flag, hypothesis = test["eligible"], test.get("hypothesis")
        if type(flag) is not bool or "evidence" in test or not isinstance(hypothesis, str) or not hypothesis.strip():
            raise ValueError(f"tests[{index}].eligible: use true/false, hipótese de teste e omita evidence.")
        evidence = [{"source": "hypothesis", "quote": hypothesis}] if flag else None
        return {key: value for key, value in test.items() if key != "eligible"} | {"evidence": evidence}
    evidence = test.get("evidence")
    if isinstance(evidence, dict):
        rows = [evidence] if "source" in evidence else list(evidence.values())
        if all(row is None or (isinstance(row, dict) and {"source", "quote"} <= row.keys()) for row in rows):
            evidence = [{"source": row["source"], "quote": row["quote"]} for row in rows if row is not None]
    if isinstance(evidence, list):
        evidence = [row | {"source": "statutes"} if isinstance(row, dict) and row.get("source") == "statute"
                    else row for row in evidence]
    return test | {"evidence": evidence}


def normalize(edit):
    if not isinstance(edit, dict) or not isinstance(edit.get("policy"), dict):
        raise ValueError("policy: informe uma política de compilação.")
    item = edit["policy"]
    when, action = item.get("when"), item.get("action")
    if not isinstance(when, dict) or not isinstance(action, dict) or not isinstance(item.get("tests"), list):
        raise ValueError("policy: informe when, action e tests com os formatos do exemplo.")
    selector = when.get("claim")
    if isinstance(selector, str) and selector not in local.CLAIMS:
        if selector.casefold() in ("applies", "applicability"):
            when = when | {"claim": "any"}
        elif rsi_policy.clean_text(selector) and not selector.startswith("(?") and rsi_policy.clean_text(when.get("semantic")):
            when = when | {"claim": "any", "semantic": f"{when['semantic']} The claim must also satisfy: {selector}"}
    if not isinstance(when.get("claim"), str) or when["claim"] not in local.CLAIMS:
        raise ValueError(f"when.claim: use {', '.join(sorted(local.CLAIMS))}. Descreva a proposição em when.semantic.")
    if not isinstance(when.get("sections"), list):
        raise ValueError("when.sections: informe uma lista de referências legais.")
    if not rsi_policy.clean_text(when.get("semantic")):
        raise ValueError("when.semantic: descreva a proposição e o erro de compilação que justificam a política.")
    if action.get("op") == "edit_program":
        if "match" in action:
            pattern = pattern_from_source(action)
            action = {key: value for key, value in action.items() if key not in {"match", "captures"}} | {"pattern": pattern}
        elif "pattern" in action and "captures" not in action:
            action = action | {"pattern": normalize_pattern(action["pattern"])}
        else:
            raise ValueError("action.match: informe o trecho antigo e suas capturas, como no exemplo.")
        action = {"declare": {}, "redefine": {}, "bind_claim": {}} | action
    elif action.get("op") != "program_template":
        raise ValueError("action.op: use edit_program ou program_template.")
    tests = [normalize_test(test, index) for index, test in enumerate(item["tests"], 1)]
    return edit | {"policy": item | {"when": when, "action": action, "tests": tests}}


def repair_programs(case, steps, laws):
    state = rsi_repair.state_for(case["prediction"])
    before = state["program"]
    for step in steps:
        patch = rsi_repair.normalize_patch(step["proposal"], laws)
        state, _ = rsi_repair.application(state, patch, case["text"])
    return {"original": before, "verified": state["program"]}


def source_checks(item, examples):
    policy, plan = adaptive.validate_policy(item)
    checks = {}
    for ref, source in examples.items():
        programs = source.get("compiler_programs")
        if not programs:
            continue
        question = source["hypothesis"]
        values = local.claim_facts(question)
        if not adaptive.allowed(policy["when"], question, values):
            checks[ref] = "outside_scope"
            continue
        original = programs["original"]
        try:
            patch = adaptive.compile_patch(policy, plan, original, values)
            if patch is None:
                checks[ref] = "no_structural_match"
                continue
            replay = adaptive.patched_program(original, patch, question)
        except (ValueError, TypeError, KeyError):
            checks[ref] = "invalid_program"
            continue
        checks[ref] = "same_program" if replay == programs["verified"] else "valid_edit"
    return checks
