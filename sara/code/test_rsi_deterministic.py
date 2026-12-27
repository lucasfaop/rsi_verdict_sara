import unittest
from unittest.mock import Mock

import rsi_blocks
import rsi_compile
import rsi_credit
import rsi_deterministic as local
import run


TAX = "Alice has to pay $9 in taxes under section 1(a)."
CENT = "Alice has to pay $9.50 in taxes under section 1(a)."
VARS = {"base": {"type": "Real", "meaning": "Base amount"}}
PROGRAM = {"target": "The reported tax", "rule": "base + 1 == 9", "variables": VARS}
CONTEXT = {"text": "The base amount is 8.28.", "hypothesis": TAX, "statutes": "fixture"}
FACTS = {"facts": {"base": {"value": 8.28, "quote": "8.28"}}}
ROUND = {
    "id": "whole-dollar-final-comparison", "stage": "compile", "description": "Compare the final tax at reporting precision",
    "when": {"sections": ["1"], "claim": "whole-dollar-tax"},
    "action": {"op": "replace_subtree", "pattern": ["=", {"bind": "computed", "type": "Real", "form": "arithmetic"},
           {"bind": "reported", "type": "Int", "form": "claim_amount"}],
           "replacement": "computed >= 0 and 2 * reported - 1 <= 2 * computed and 2 * computed < 2 * reported + 1"},
    "tests": [{"hypothesis": TAX, "variables": {"base": "Real"}, "before": "base + 1 == 9",
               "after": "base + 1 >= 0 and 2 * 9 - 1 <= 2 * (base + 1) and 2 * (base + 1) < 2 * 9 + 1"},
              {"hypothesis": CENT, "variables": {"base": "Real"}, "before": "base + 1 == 9", "after": None}],
}


def read_total_policy(anchor="of ", label="observed-total"):
    variable = {"name": "total", "type": "Real", "meaning": "total"}
    return {"id": label, "stage": "extract", "description": "Read the observed total",
            "when": {"sections": [], "claim": "any", "type": "Real", "field_contains": ["total"]},
            "action": {"op": "read_number", "anchor": anchor},
            "tests": [{"hypothesis": "Example", "text": "A total " + anchor + "100.", "variable": variable,
                       "before": None, "after": {"value": 100, "quote": anchor + "100"}},
                      {"hypothesis": "Example", "text": "A total " + anchor + "100 and another " + anchor + "90.",
                       "variable": variable, "before": None, "after": None}]}


class DeterministicTests(unittest.TestCase):
    def test_compile_policy_is_applied_without_online_policy_models(self):
        proposal = {"changes": [{"op": "upsert", "evidence": ["g1"], "policy": ROUND}]}
        config = local.apply_edits(rsi_blocks.EMPTY, proposal, {"g1": {"compile"}})
        for rule in (PROGRAM["rule"], "9 == base + 1"):
            with self.subTest(rule=rule):
                model = Mock()
                model.ask.side_effect = [PROGRAM | {"rule": rule}, FACTS]
                result = local.GuidedModel(model, config).predict(CONTEXT)
                self.assertEqual([call.args[0] for call in model.ask.call_args_list], [rsi_compile.PSEUDOCODE, run.EXTRACT])
                self.assertEqual(result["block_ids"], [ROUND["id"]])
                self.assertTrue(result["decision"])
                ledger = {}
                rsi_credit.record_credit(ledger, result, True, 1, rsi_credit.DEFAULT_WEIGHTS)
                self.assertEqual(next(iter(ledger.values()))["accuracy_score"], "1")

    def test_scope_ambiguous_subtree_and_conflicts_keep_the_original(self):
        for question, rule, policies, conflicts in (
            (CENT, PROGRAM["rule"], [ROUND], 0),
            (TAX, "base + 1 == 9 or base + 2 == 9", [ROUND], 0),
            (TAX, PROGRAM["rule"], [ROUND, ROUND | {"id": "second-block"}], 2),
        ):
            with self.subTest(question=question, rule=rule):
                model = Mock()
                model.ask.side_effect = [PROGRAM | {"rule": rule}, FACTS]
                result = local.GuidedModel(model, {"blocks": policies, "guidance": []}).predict(CONTEXT | {"hypothesis": question})
                self.assertFalse(result["block_ids"])
                self.assertEqual(len(result["stages"]["compile"]["conflicts"]), conflicts)
                self.assertEqual(result["program"]["rule"], rsi_compile.normalize(PROGRAM | {"rule": rule}, "pseudocode")["rule"])

    def test_extract_retry_requests_only_invalid_keys_and_skips_positional_alias(self):
        variables = VARS | {"total": {"type": "Real", "meaning": "total"}}
        program = PROGRAM | {"rule": "base + 1 > total", "variables": variables}
        model = Mock()
        model.ask.side_effect = [program, {"facts": FACTS["facts"] | {"v2": {"value": 99, "quote": "99"}}},
                                 {"facts": {"base": {"value": 99, "quote": "99"},
                                            "total": {"value": 9, "quote": "total was 9"}}}]
        context = CONTEXT | {"text": "The base amount is 8.28, an earlier estimate was 99, and the total was 9."}
        result = local.GuidedModel(model, rsi_blocks.EMPTY).predict(context)
        request = model.ask.call_args_list[2].args[1]
        self.assertEqual(set(request["variables"]), {"total"})
        self.assertEqual(result["facts"]["base"], FACTS["facts"]["base"])
        self.assertEqual(result["facts"]["total"]["value"], 9)
        self.assertEqual(result["stages"]["extract"]["unexpected_keys"], ["v2"])
        self.assertFalse(result["credit_comparisons"])
        self.assertTrue(result["decision"])

    def test_extraction_policy_uses_only_unique_grounded_number(self):
        policy = read_total_policy()
        local.validate_policy(policy, check_tests=True)
        model = Mock()
        program = PROGRAM | {"rule": "total == 100", "variables": {"total": {"type": "Real", "meaning": "total"}}}
        model.ask.side_effect = [program, {"facts": {"total": {"value": None, "quote": None}}}]
        result = local.GuidedModel(model, {"blocks": [], "guidance": [policy]}).predict(CONTEXT | {"text": "Paid 51 of 100."})
        self.assertEqual(model.ask.call_count, 2)
        self.assertTrue(result["decision"])
        self.assertEqual(result["facts"]["total"], {"value": 100, "quote": "of 100"})
        self.assertEqual(result["credit_comparisons"][0]["before"]["status"], "abstention")

    def test_semantic_extraction_uses_original_output_and_grounded_number(self):
        policy = read_total_policy() | {
            "when": {"sections": ["1"], "claim": "any", "type": "Real", "field_contains": [],
                     "semantic": "Use the allowed total for the claimant, excluding the estimate."},
            "action": {"op": "read_evidence_number"},
        }
        text = "The estimate was 51. The allowed total was 100."
        evidence = [{"source": "text", "quote": "The allowed total was 100"}]
        example = {"hypothesis": TAX, "text": text, "variable": {"name": "total", "type": "Real", "meaning": "amount"},
                   "before": None, "after": {"value": 100, "quote": evidence[0]["quote"]}, "evidence": evidence}
        policy["tests"] = [example, example | {"after": None, "evidence": None}]
        local.validate_policy(policy, check_tests=True)
        for spans, applied in ((evidence, True), ([{"source": "text", "quote": "invented 100"}], False),
                               ([{"source": "text", "quote": text}], False)):
            with self.subTest(spans=spans):
                model, eligibility = Mock(), Mock()
                program = PROGRAM | {"rule": "total == 100", "variables": {"total": {"type": "Real", "meaning": "amount"}}}
                raw = {"facts": {"total": {"value": None, "quote": None}}}
                model.ask.side_effect = [program, raw]
                eligibility.ask.return_value = {"matches": [{"id": policy["id"], "field": "total", "evidence": spans}]}
                guided = local.GuidedModel(model, {"blocks": [], "guidance": [policy]}, eligibility=eligibility)
                result = guided.predict(CONTEXT | {"text": text})
                self.assertEqual(eligibility.ask.call_args.args[1]["original_output"]["raw"], raw)
                self.assertEqual(bool(result["stages"]["extract"]["applied"]), applied)
                self.assertEqual(result["decision"], True if applied else None)
                self.assertEqual(model.ask.call_count, 2)
        eligibility.reset_mock()
        model.ask.side_effect = [program, raw]
        guided.predict(CONTEXT | {"text": text, "hypothesis": "Section 60 applies."})
        eligibility.ask.assert_not_called()

    def test_semantic_compilation_receives_the_generated_program(self):
        policy = ROUND | {
            "when": ROUND["when"] | {"semantic": "The hypothesis reports a tax in whole dollars."},
            "tests": [ROUND["tests"][0] | {"evidence": [{"source": "hypothesis", "quote": "$9 in taxes"}]},
                      ROUND["tests"][0] | {"after": None, "evidence": None}],
        }
        local.validate_policy(policy, check_tests=True)
        model, eligibility = Mock(), Mock()
        model.ask.side_effect = [PROGRAM, FACTS]
        eligibility.ask.return_value = {"matches": [{"id": policy["id"], "field": None,
                                        "evidence": [{"source": "hypothesis", "quote": "$9 in taxes"}]}]}
        result = local.GuidedModel(model, {"blocks": [policy], "guidance": []}, eligibility=eligibility).predict(CONTEXT)
        self.assertTrue(result["decision"])
        self.assertRegex(eligibility.ask.call_args.args[0], r"\bJSON\b")
        self.assertEqual(eligibility.ask.call_args.args[1]["original_output"]["raw"], PROGRAM)
        self.assertEqual(result["block_ids"], [policy["id"]])

    def test_coder_rules_require_grounded_actions_and_inactive_tests(self):
        with self.assertRaisesRegex(ValueError, "controle"):
            local.validate_policy(ROUND | {"tests": ROUND["tests"][:1]}, check_tests=True)
        with self.assertRaisesRegex(ValueError, "captura"):
            local.validate_policy(ROUND | {"action": ROUND["action"] | {"replacement": "True"}})
        with self.assertRaisesRegex(ValueError, "mesma|etapa|evidência"):
            local.apply_edits(rsi_blocks.EMPTY, {"changes": [{"op": "upsert", "policy": ROUND, "evidence": ["g1"]}]},
                              {"g1": {"extract"}})

    def test_boolean_and_quote_repairs_are_typed_and_grounded(self):
        when = {"sections": [], "claim": "any", "type": "Bool", "field_contains": []}
        spec = {"type": "Bool", "meaning": "Has a declared status"}
        text = "The person qualifies. The status began in 2017."
        cast = {"when": when, "action": {"op": "cast_boolean_01"}}
        values = local.claim_facts("Example")
        result = local.extract_value(cast, "status", spec, {"value": 1, "quote": "The person qualifies"}, "Example", text, values)
        self.assertIs(result["value"], True)
        self.assertIsNone(local.extract_value(cast, "status", spec, {"value": 1, "quote": "invented"}, "Example", text, values))
        quote = {"when": when, "action": {"op": "restore_quote"}}
        result = local.extract_value(quote, "status", spec, {"value": True, "quote": "The person ... began in 2017"},
                                     "Example", text, values)
        self.assertEqual(result["quote"], text[:-1])


if __name__ == "__main__":
    unittest.main()
