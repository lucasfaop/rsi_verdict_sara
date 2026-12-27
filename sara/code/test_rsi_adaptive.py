from argparse import Namespace
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import rsi
import rsi_adaptive as adaptive
import rsi_compile
import rsi_compile_coder as compile_coder
import rsi_credit
import rsi_deterministic as deterministic
import run
from test_rsi_deterministic import CONTEXT, FACTS, PROGRAM, ROUND, TAX


def catalog(*policies):
    return {"blocks": [p for p in policies if p["stage"] == "compile"],
            "guidance": [p for p in policies if p["stage"] == "extract"]}


class AdaptiveTests(unittest.TestCase):
    def test_compiler_coder_repairs_a_schema_error_and_records_source_replay(self):
        key = "compile-contract-g1"
        proposal = {"op": "upsert", "policy": deepcopy(compile_coder.EXAMPLE), "evidence": [key]}
        invalid = deepcopy(proposal)
        invalid["policy"]["action"]["captures"].pop("threshold")
        coder = Mock()
        reply = {"status": "proposed", "reason": "Use the intended person's age.", "policy_id": None}
        coder.ask.side_effect = [reply | {"changes": [invalid]}, reply | {"changes": [proposal]}]
        synthetic = proposal["policy"]["tests"][0]
        target = synthetic["hypothesis"]
        original = rsi_compile.normalize({"rule": synthetic["before"], "target": target,
                                          "variables": synthetic["variables"]}, "pseudocode")
        verified = rsi_compile.normalize({"rule": synthetic["after"], "target": target,
                                          "variables": synthetic["after_variables"]}, "pseudocode")
        group = {"verified_repairs": {"d1c": {"hypothesis": target, "compiler_programs": {
            "original": original, "verified": verified}}}}
        config, decision = rsi.adaptive_code_group(coder, key, group, "fixture", catalog(), "compile_contract")
        retry = coder.ask.call_args.args[1]
        self.assertIn("any", retry["compiler_authoring"]["claim_values"])
        self.assertIn("action.match", retry["rejected_proposals"][0]["error"])
        self.assertEqual(decision["source_checks"], {proposal["policy"]["id"]: {"d1c": "same_program"}})
        self.assertEqual(config["blocks"][0]["action"]["pattern"][1],
                         {"bind": "old_age", "type": "Int", "form": "variable"})
        self.assertEqual(len(decision["rejected_proposals"]), 1)

    def test_archived_capture_and_claim_shorthand_preserve_the_semantic_condition(self):
        proposal = {"op": "upsert", "policy": deepcopy(compile_coder.EXAMPLE), "evidence": ["group"]}
        item = proposal["policy"]
        item["when"]["claim"] = "The claim asks about the age of the spouse"
        item["action"].pop("match")
        item["action"].pop("captures")
        item["action"]["pattern"] = [">=", {"capture": "old_age", "type": "Int", "form": "variable"},
                                     {"capture": "threshold", "type": "Int", "form": "literal"}]
        result = compile_coder.normalize(proposal)["policy"]
        adaptive.validate_policy(result, check_tests=True)
        self.assertEqual(result["when"]["claim"], "any")
        self.assertIn(item["when"]["claim"], result["when"]["semantic"])

    def test_compiler_template_reads_the_claim_value_without_declaring_it_for_extraction(self):
        spec = {"type": "Real", "meaning": "Total paid to the worker"}
        test = {"hypothesis": "Under section 700(a), the total payment was $120.", "variables": {}, "before": None,
                "after": "total_paid == 120", "after_variables": {"total_paid": spec}, "eligible": True}
        item = {"id": "compare-the-payment-with-the-stated-amount", "stage": "compile",
                "description": "Compare a stated payment with the total paid.",
                "when": {"sections": ["700(a)"], "claim": "whole-dollar-amount",
                         "semantic": "The question asks for the total paid."},
                "action": {"op": "program_template", "rule": "total_paid == claimed",
                           "variables": {"total_paid": spec}, "bind_claim": {"claimed": "claim_amount"}},
                "tests": [test, test | {"hypothesis": "Under section 700(a), what was paid?", "after": None}]}
        item = compile_coder.normalize({"policy": item})["policy"]
        policy, plan = adaptive.validate_policy(item, check_tests=True)
        question = "Under section 700(a), the total payment was $235."
        patch = adaptive.compile_patch(policy, plan, None, deterministic.claim_facts(question))
        program = adaptive.patched_program(None, patch, question)
        self.assertEqual(program["rule"], ["=", "total_paid", 235])
        self.assertEqual(program["variables"], {"total_paid": spec})

    def test_exclusion_and_off_scope_reviewer_trial_keep_the_typed_guard(self):
        policy = ROUND | {"when": ROUND["when"] | {"exclude_sections": ["1(c)"]}}
        case = CONTEXT | {"id": "excluded", "hypothesis": TAX.replace("1(a)", "1(c)(i)")}
        model, eligibility = Mock(), Mock()
        model.ask.side_effect = lambda prompt, payload: PROGRAM if prompt == rsi_compile.PSEUDOCODE else FACTS
        guided = adaptive.GuidedModel(model, catalog(policy), eligibility=eligibility)
        initial = guided.predict(case)
        self.assertFalse(initial["decision"])
        receipt = adaptive.stage_receipt(policy, case["hypothesis"])
        memory = adaptive.empty_memory()
        adaptive.remember(memory, policy, case["hypothesis"], None, group="first", source_pairs=[])
        row = case | {"prediction": initial, "position": 1, "status": "wrong", "sections": ["1(c)(i)"],
                      "families": {"1"}, "pair": 2, "label": True}
        feedback, _ = rsi.adaptive_scope_trials([row], catalog(policy), {}, memory,
                                               {"inference": model, "eligibility": eligibility}, case["statutes"])
        self.assertEqual(feedback["d1c"]["evidence"]["scope_trial"]["policy"], adaptive.token(receipt))
        self.assertEqual(feedback["d1c"]["evidence"]["scope_trial"]["after"], "correct")
        eligibility.ask.assert_not_called()

    def test_compiler_changes_contract_and_extracts_only_the_new_fact(self):
        own = {"type": "Int", "meaning": "Taxpayer age at year end"}
        spouse = {"type": "Int", "meaning": "Spouse age at year end"}
        gate = {"type": "Bool", "meaning": "Other eligibility condition"}
        question = "Section 63(f) applies to the spouse."
        text = "The taxpayer was 60. The spouse was 70. The other condition was met."
        original = {"target": "Spouse age", "variables": {"own": own, "gate": gate}, "rule": "gate and own >= 65"}
        evidence = [{"source": "hypothesis", "quote": "applies to the spouse"}]
        positive = {"hypothesis": question, "variables": original["variables"], "before": original["rule"],
                    "after": "gate and spouse_age >= 65", "evidence": evidence,
                    "after_variables": {"gate": gate, "spouse_age": spouse}}
        policy = {
            "id": "use-spouse-age", "stage": "compile", "description": "Use the required person's age.",
            "when": {"sections": ["63(f)"], "claim": "any", "semantic": "The age requirement concerns the spouse."},
            "action": {"op": "edit_program",
                       "pattern": [">=", {"bind": "age", "type": "Int", "form": "variable"}, 65],
                       "replacement": "spouse_age >= 65", "declare": {"spouse_age": spouse},
                       "redefine": {}, "bind_claim": {}},
            "tests": [positive, positive | {"after": None, "evidence": None}],
        }
        adaptive.validate_policy(policy, check_tests=True)
        model, eligibility = Mock(), Mock()
        model.ask.side_effect = [original, {"facts": {"own": {"value": 60, "quote": "taxpayer was 60"},
                                                      "gate": {"value": True, "quote": "condition was met"}}},
                                 {"facts": {"spouse_age": {"value": 70, "quote": "spouse was 70"}}}]
        eligibility.ask.return_value = {"matches": [{"id": policy["id"], "field": None, "evidence": evidence}]}
        result = adaptive.GuidedModel(model, catalog(policy), eligibility=eligibility).predict(
            {"hypothesis": question, "text": text, "statutes": "fixture"})
        self.assertTrue(result["decision"])
        self.assertEqual(set(model.ask.call_args_list[2].args[1]["variables"]), {"spouse_age"})
        self.assertEqual(result["credit_comparisons"][0]["before"]["decision"], False)

    def test_reread_batches_fields_and_can_correct_a_previously_filled_value(self):
        field = {"name": "v1", "type": "Real", "meaning": "Value actually paid"}
        text = "The estimate was 51. The actual payment was 80."
        guide = {"id": "identify-actual-payment", "stage": "extract", "description": "Identify a paid amount.",
                 "when": {"type": "Real", "role": "actual payment", "field_terms": ["paid", "payment"]},
                 "action": {"op": "reread", "guide": "Use the amount disbursed, excluding estimates."},
                 "tests": [{"variable": field, "text": "She disbursed $500.", "after": {"value": 500, "quote": "disbursed $500"}},
                           {"variable": field, "text": "She estimated $100.", "after": None}]}
        adaptive.validate_policy(guide, check_tests=True)
        program = {"target": "Actual payment", "variables": {"v1": {"type": "Real", "meaning": field["meaning"]},
                   "v2": {"type": "Real", "meaning": "A second amount"}}, "rule": "v1 == 80 and v2 == 80"}
        raw = {"facts": {"v1": {"value": 51, "quote": "estimate was 51"}, "v2": {"value": None, "quote": None}}}
        facts = {"facts": {key: {"policy_id": guide["id"], "value": 80, "quote": "actual payment was 80"}
                           for key in ("v1", "v2")}}
        model, eligibility = Mock(), Mock()
        model.ask.side_effect = [program, raw, facts]
        result = adaptive.GuidedModel(model, catalog(guide), eligibility=eligibility).predict(CONTEXT | {"text": text})
        self.assertTrue(result["decision"])
        self.assertEqual(model.ask.call_args.args[0], adaptive.REREAD)
        self.assertEqual(set(model.ask.call_args.args[1]["fields"]), {"v1", "v2"})
        self.assertNotIn("facts", model.ask.call_args.args[1])
        eligibility.ask.assert_not_called()

    def test_credit_preserves_positive_branches_and_keeps_a_negative_history(self):
        memory = adaptive.empty_memory()
        adaptive.remember(memory, ROUND, TAX, None, group="first", source_pairs=[1])
        for pair, area, before, after in [(1, "1(a)", "wrong", "correct"), (2, "1(b)", "wrong", "correct"),
                                          (3, "1(c)", "correct", "wrong")]:
            receipt = adaptive.stage_receipt(ROUND, TAX.replace("1(a)", area))
            for _ in range(2):
                adaptive.observe(memory, str(pair), pair, before, after, [receipt], rsi_credit.DEFAULT_WEIGHTS)
        active, routing, decisions = adaptive.freeze(catalog(ROUND), memory)
        self.assertEqual(active, catalog(ROUND))
        self.assertEqual(list(routing["routes"].values()), [["1(b)"]])
        self.assertEqual(decisions[0]["branches"], {"1(a)": "pending", "1(b)": "active", "1(c)": "suspended"})
        self.assertEqual(len(memory["events"]), 3)

    def test_exclusions_require_independent_confirmation_across_pairs(self):
        memory = adaptive.empty_memory()
        original = adaptive.remember(memory, ROUND, TAX, None, group="base", source_pairs=[])
        variant = ROUND | {"when": ROUND["when"] | {"exclude_sections": ["1(c)"]}}
        adaptive.remember(memory, variant, TAX, original, group="exclusion", source_pairs=[1])
        question = TAX.replace("1(a)", "1(c)(i)")
        old = adaptive.stage_receipt(ROUND, question)
        new = adaptive.stage_receipt(variant, question)
        adaptive.observe(memory, "old", 1, "wrong", "correct", [old], rsi_credit.DEFAULT_WEIGHTS)
        adaptive.observe(memory, "excluded-2", 2, "wrong", "correct", [new], rsi_credit.DEFAULT_WEIGHTS,
                         kind="exclusions", excluded="1(c)")
        _, routing, _ = adaptive.freeze(catalog(variant), memory, min_exclusion_pairs=2)
        self.assertFalse(routing["vetoes"])
        adaptive.observe(memory, "excluded-3", 3, "wrong", "correct", [new], rsi_credit.DEFAULT_WEIGHTS,
                         kind="exclusions", excluded="1(c)")
        _, routing, _ = adaptive.freeze(catalog(variant), memory, min_exclusion_pairs=2)
        self.assertEqual(routing["vetoes"], {"block:" + ROUND["id"]: ["1(c)"]})

    def test_single_repair_can_create_a_sister_policy_with_its_own_scope(self):
        key = "compile_contract-g1"
        sister = deepcopy(compile_coder.EXAMPLE)
        sister["id"] = "use-spouse-age-in-sister-clause"
        sister["when"]["sections"] = ["700(b)"]
        for example in sister["tests"]:
            example["hypothesis"] = example["hypothesis"].replace("700(a)", "700(b)")
        sister["tests"].insert(1, sister["tests"][0] | {
            "before": "age >= 51", "after": "spouse_age >= 51"})
        origins = {"d1c": {"sections": ["700(a)"]}}
        scopes = compile_coder.scope_options(origins, {"700(a)": {1}, "700(b)": {2}}, {1})
        coder = Mock()
        coder.ask.return_value = {"status": "proposed", "policy_id": None, "reason": "Both clauses refer to a spouse.",
                                  "changes": [{"op": "upsert", "policy": sister, "evidence": [key],
                                               "scope_note": "Section 700(b) uses the spouse's age in a separate claim."}]}
        config, decision = rsi.adaptive_code_group(coder, key, {"verified_repairs": origins, "scope_options": scopes},
                                                  "Synthetic provisions", catalog(), "compile_contract")
        self.assertEqual(config["blocks"][0]["when"]["sections"], ["700(b)"])
        self.assertEqual(decision["scope_assessments"][sister["id"]]["kind"], "sister")
        self.assertIn({"reference": "700", "relationship": "ancestor", "training_pairs": 2, "independent_pairs": 1},
                      coder.ask.call_args.args[1]["aggregated_evidence"]["scope_options"])

    def test_untargeted_regression_suspends_only_the_tested_branch(self):
        policy = ROUND | {"when": {"sections": ["63(c)"], "claim": "whole-dollar-amount"}}
        q = "Section 63(c)(2) prescribes an amount of $9."
        case = {"id": "regression", "hypothesis": q, "text": CONTEXT["text"]}
        memory = adaptive.empty_memory()
        identity = adaptive.remember(memory, policy, q, None, group="before", source_pairs=[1])
        receipt = adaptive.stage_receipt(policy, "Section 63(c)(1) prescribes an amount of $9.")
        adaptive.observe(memory, "gain", 2, "wrong", "correct", [receipt], rsi_credit.DEFAULT_WEIGHTS)
        model = Mock()
        model.ask.side_effect = lambda prompt, payload: PROGRAM if prompt == rsi_compile.PSEUDOCODE else FACTS
        guided = adaptive.GuidedModel(model, catalog(policy), eligibility=Mock())
        result = guided.predict(rsi.context(case, "fixture"))
        rsi.adaptive_credit(guided, case, result, False, 3, "fixture", memory, rsi_credit.DEFAULT_WEIGHTS, targets=set())
        self.assertEqual(adaptive.suspended(memory), {identity: ["63(c)(2)"]})
        _, routing, decisions = adaptive.freeze(catalog(policy), memory)
        self.assertEqual(decisions[0]["branches"], {"63(c)(1)": "active", "63(c)(2)": "suspended"})
        expanded, routing, pending = adaptive.test_catalog(catalog(policy), {"routing": routing, "policy_decisions": decisions},
                                                           include_pending=True)
        test_model = adaptive.GuidedModel(model, expanded, eligibility=Mock(), pending=pending,
                                          blocked=routing["blocked"], routes=routing["routes"])
        self.assertFalse(test_model.policies("blocks", q))
        self.assertEqual(test_model.policies("blocks", q.replace("(2)", "(3)"))[0][1]["policy_state"], "pending")
        self.assertEqual(test_model.policies("blocks", q.replace("(2)", "(1)"))[0][1]["policy_state"], "active")

    def test_pending_versions_never_displace_an_approved_version(self):
        first = ROUND
        second = ROUND | {"description": "Newest unapproved version"}
        third = ROUND | {"description": "Older unapproved version"}
        stamps = [adaptive.token(adaptive.stage_receipt(item, TAX)) for item in (first, second, third)]
        model = adaptive.GuidedModel(Mock(), {"blocks": [first, third, second], "guidance": []}, eligibility=Mock(),
                                     routes={stamps[0]: ["1(a)"]}, pending=[stamps[1], stamps[2], stamps[0]],
                                     blocked={stamps[1]: ["1(c)"]})
        for area, expected in (("1(a)", first), ("1(b)", second)):
            self.assertEqual(model.policies("blocks", TAX.replace("1(a)", area))[0][0], expected)
        self.assertFalse(model.policies("blocks", TAX.replace("1(a)", "1(c)")))

    def test_expansion_credit_counts_only_cases_admitted_by_the_new_scope(self):
        narrow = ROUND | {"when": ROUND["when"] | {"sections": ["1(a)"]}}
        memory = adaptive.empty_memory()
        previous = adaptive.remember(memory, narrow, TAX, None, group="first", source_pairs=[1])
        current = adaptive.remember(memory, ROUND, TAX, previous, group="expansion", source_pairs=[1])
        model = Mock()
        model.ask.side_effect = lambda prompt, payload: PROGRAM if prompt == rsi_compile.PSEUDOCODE else FACTS
        guided = adaptive.GuidedModel(model, catalog(ROUND), eligibility=Mock())
        for index, ref in enumerate(("1(a)", "1(b)"), 2):
            case = CONTEXT | {"id": str(index), "hypothesis": TAX.replace("1(a)", ref)}
            result = guided.predict(case)
            rsi.adaptive_credit(guided, case, result, True, index, "fixture", memory, rsi_credit.DEFAULT_WEIGHTS)
        evidence = adaptive.evidence(memory)
        self.assertEqual(evidence[previous, "1(a)", ()]["independent_gained"], 1)
        self.assertEqual(evidence[current, "1(b)", ()]["independent_gained"], 1)
        self.assertNotIn((current, "1(a)", ()), evidence)

    def test_adaptive_train_uses_specialized_coder_and_resumes(self):
        # A source branch supplies the repair; a different branch supplies the credit.
        cases = [{"id": key, "text": CONTEXT["text"], "hypothesis": TAX.replace("1(a)", ref)}
                 for key, ref in (("source", "1(a)"), ("held", "1(b)"))]
        batches = [[c] for c in cases]
        labels = dict.fromkeys(("source", "held"), True)
        events = []
        family_policy = ROUND | {"tests": ROUND["tests"] + [ROUND["tests"][0] | {
            "hypothesis": TAX.replace("1(a)", "1(b)"), "before": "9 == base + 1"}]}

        class OfflineModel:
            def __init__(self, name, **kwargs):
                self.name, self.base = name, "offline://adaptive"

            def ask(self, prompt, payload, *, validate=None):
                events.append(self.name)
                if self.name == "infer":
                    return PROGRAM if prompt == rsi_compile.PSEUDOCODE else FACTS
                if self.name == "review":
                    return {"action": "patch", "stage": "compile", "finding": "Use whole-dollar precision.",
                            "conditions": "When a whole-dollar tax is claimed.", "basis": "",
                            "edit": {"path": [], "replacement": "base + 1 >= 0 and 2 * 9 - 1 <= 2 * (base + 1) and 2 * (base + 1) < 2 * 9 + 1"}}
                if self.name == "aggregate":
                    return validate({"interventions": [{"stage": "compile", "intervention": "Compare at reporting precision.",
                                                       "conditions": "Whole-dollar final tax.",
                                                       "evidence": list(payload["feedback"])}]})
                if self.name != "local-coder":
                    raise AssertionError(self.name)
                return {"status": "proposed", "reason": "Same mechanism across section 1.", "policy_id": None,
                        "changes": [{"op": "upsert", "evidence": [payload["group"]], "policy": family_policy,
                                     "scope_note": "The same final tax comparison occurs in sister clauses."}]}

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            args = Namespace(run_dir=folder, seed=1, batches=2, evaluations=2, inference_model="infer",
                             reviewer_model="review", coder_model="other-coder", aggregator_model="aggregate",
                             eligibility_model=None, coder_local_compile_model="local-coder", reward_correct=1,
                             penalty_wrong=-2, penalty_abstention=-0.5, penalty_error=-1, review_budget=2,
                             min_credit_pairs=1, final_validation_size=0)
            with (patch.object(rsi, "Model", OfflineModel), patch.object(rsi, "public_cases", return_value=cases) as public,
                  patch.object(rsi, "training_pairs", return_value=(batches, labels)),
                  patch.object(rsi, "rotation_batches", return_value=batches), patch("builtins.print")):
                rsi.train_adaptive(args)
                public.assert_called_once_with("train", 176)
                self.assertIn("local-coder", events)
                final = rsi.load(folder / "final.json")
                self.assertEqual(final["config"], catalog(family_policy))
                self.assertEqual(list(final["routing"]["routes"].values()), [["1(b)"]])
                events.clear()
                rsi.train_adaptive(args)
                self.assertEqual(events, [])
                holdout = [cases[1] | {"id": "official-active"}, cases[0] | {"id": "official-pending"}]
                read = rsi.load
                with (patch.object(rsi, "public_cases", return_value=holdout) as official,
                      patch.object(rsi, "load", side_effect=lambda path: {c["id"]: {"label": True} for c in holdout}
                                   if path == rsi.PRIVATE / "gold.json" else read(path))):
                    rsi.evaluate(Namespace(run_dir=folder, checkpoint=None))
                    official.assert_called_once_with("test", 100)
                    rsi.evaluate(Namespace(run_dir=folder, checkpoint=None, include_pending=True))
                default = read(folder / "test/metrics.json")
                experimental = read(folder / "test-with-pending/metrics.json")
                hit = {"block:" + ROUND["id"]: 1}
                self.assertEqual(default["policy_uses"], hit)
                self.assertFalse(default["pending_policy_uses"])
                self.assertEqual(experimental["active_policy_uses"], hit)
                self.assertEqual(experimental["pending_policy_uses"], hit)
                self.assertEqual(read(folder / "final.json"), final)


if __name__ == "__main__":
    unittest.main()
