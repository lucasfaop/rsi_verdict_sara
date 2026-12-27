from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import rsi
import rsi_compile


PROGRAM = {
    "target": "Did the person pay more than half of the total?",
    "variables": {
        "paid": {"type": "Real", "meaning": "Amount the person paid"},
        "total": {"type": "Real", "meaning": "Total household cost"},
    },
    "rule": "2 * paid > total",
}
RULE = [">", ["*", 2, "paid"], "total"]
CONTEXT = {"text": "Paid 50. Total 100.", "hypothesis": "Section 7703(b)(2) applies.", "statutes": "Fixture"}
FACTS = {"facts": {"paid": {"value": 50, "quote": "Paid 50"},
                   "total": {"value": 100, "quote": "Total 100"}}}


class CompilerTests(unittest.TestCase):
    def test_both_formats_produce_the_same_program_and_decision(self):
        for compile_format, raw_rule in (("json", RULE), ("pseudocode", PROGRAM["rule"])):
            for payment, expected in ((49, False), (50, False), (51, True), (None, None)):
                with self.subTest(compile_format=compile_format, payment=payment):
                    text = "No payment reported." if payment is None else f"Paid {payment}"
                    facts = FACTS["facts"] | {"paid": {"value": payment, "quote": text if payment is not None else None}}
                    model = Mock()
                    model.ask.side_effect = [PROGRAM | {"rule": raw_rule}, {"facts": facts}]
                    guided = rsi.ValidatedGuidedModel(model, rsi.EMPTY_CONFIG, compile_format)
                    result = guided.predict(CONTEXT | {"text": text + ". Total 100."})
                    self.assertIs(result["decision"], expected)
                    self.assertEqual(result["program"], PROGRAM | {"rule": RULE})
                    self.assertEqual(model.ask.call_count, 2)
                    compile_request, extraction = model.ask.call_args_list
                    self.assertNotIn("text", compile_request.args[1])
                    self.assertEqual(extraction.args[1]["variables"], PROGRAM["variables"])

    def test_parser_supports_precedence_chains_and_conditionals(self):
        source = "not blocked and (10 < paid <= total if applies else paid == 0)"
        expected = ["and", ["not", "blocked"],
                    ["ite", "applies", ["and", ["<", 10, "paid"], ["<=", "paid", "total"]],
                     ["=", "paid", 0]]]
        variables = PROGRAM["variables"] | {name: {"type": "Bool", "meaning": name} for name in ("blocked", "applies")}
        self.assertEqual(rsi_compile.normalize(PROGRAM | {"rule": source, "variables": variables},
                                               "pseudocode")["rule"], expected)

    def test_invalid_rules_do_not_pass_local_validation(self):
        for source in ("2 * paid", "paid + True > total", "paid > missing", "helper(paid)", "paid >"):
            with self.subTest(source=source), self.assertRaises(ValueError):
                rsi_compile.normalize(PROGRAM | {"rule": source}, "pseudocode")
        with self.assertRaises(ValueError):
            rsi_compile.normalize(PROGRAM | {"rule": ["not", True, False]}, "json")

    def test_repair_gets_diagnostic_before_extraction(self):
        bad = PROGRAM | {"rule": "paid > unknown"}
        model = Mock()
        model.ask.side_effect = [bad, PROGRAM, FACTS]
        guided = rsi.ValidatedGuidedModel(model, rsi.EMPTY_CONFIG, "pseudocode")
        result = guided.predict(CONTEXT)
        self.assertIs(result["decision"], False)
        self.assertEqual(result["compile_source"], PROGRAM["rule"])
        self.assertEqual(len(result["compile_errors"]), 1)
        repair_prompt, repair_request = model.ask.call_args_list[1].args
        self.assertIn(rsi_compile.REPAIR, repair_prompt)
        self.assertIn("unknown", repair_request["validation_error"])
        self.assertEqual(repair_request["rejected_program"], bad)
        self.assertNotIn("text", repair_request)
        self.assertEqual(model.ask.call_args_list[2].args[0], rsi.EXTRACT)

    def test_two_invalid_compiles_score_one_technical_error_and_skip_extraction(self):
        invalid = PROGRAM | {"rule": ["not", True, False]}
        model = Mock()
        model.ask.side_effect = [invalid, invalid]
        case = {"id": "fixture", "text": CONTEXT["text"], "hypothesis": CONTEXT["hypothesis"]}
        with tempfile.TemporaryDirectory() as tmp, patch("builtins.print"):
            folder = Path(tmp)
            evaluation = rsi.score_attempt(folder, model, [case], {"fixture": True}, CONTEXT["statutes"],
                                           rsi.EMPTY_CONFIG, compile_format="json")
            cached = rsi.score_attempt(folder, model, [case], {"fixture": True}, CONTEXT["statutes"],
                                       rsi.EMPTY_CONFIG, compile_format="json")
            saved = rsi.load(folder / "predictions/fixture.json")
        self.assertEqual(model.ask.call_count, 2)
        self.assertEqual(evaluation, cached)
        self.assertEqual(evaluation["outcomes"], ["error"])
        self.assertEqual(evaluation["metrics"]["compile_repairs"], 1)
        self.assertEqual(evaluation["metrics"]["compile_failures"], 1)
        self.assertEqual(saved["compile_diagnostic"], saved["compile_errors"][-1])


if __name__ == "__main__":
    unittest.main()
