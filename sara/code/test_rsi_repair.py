import unittest
from unittest.mock import Mock

import rsi_repair


LAW = "Compare the amount for the stated proposition."
VARS = {name: {"type": "Real", "meaning": name} for name in ("paid", "total")}


def case(position, status, rule=None, *, label=True, paid=50, total=100, text="Paid 50. The total was 90; 100 was an earlier estimate."):
    program = {"target": "fixture", "variables": VARS, "rule": rule} if rule is not None else None
    facts = {name: {"value": value, "quote": str(value) if value is not None else None}
             for name, value in (("paid", paid), ("total", total))}
    return {"position": position, "status": status, "label": label, "text": text,
            "hypothesis": f"Claim {position}", "prediction": {"program": program, "facts": facts},
            "sections": ["10"], "families": {"10"}, "pair": 1}


def propose(stage, edit, finding="Check the relevant operator."):
    return {"action": "patch", "stage": stage, "finding": finding, "conditions": "Same claim and evidence scope",
            "basis": LAW, "edit": edit}


class RepairTests(unittest.TestCase):
    def test_reports_operands_and_replays_parameterized_repair_on_negative_control(self):
        source = case(1, "wrong", ["=", ["+", "paid", 1], 100], paid=99.28, text="Paid 99.28. Total 100.")
        control = case(2, "correct", ["=", ["+", "paid", 1], 105], label=False, paid=104.5,
                       text="Paid 104.5. Total 100.")
        model = Mock()
        model.ask.return_value = propose("compile", {"path": [], "slots": {"computed": [1], "claimed": [2]},
            "replacement": "computed * 2 >= claimed * 2 - 1 and computed * 2 < claimed * 2 + 1"})
        feedback, audit = rsi_repair.review_batch(model, LAW, [source, control], 5)
        self.assertEqual(audit["used"], 1)
        model.ask.assert_called_once()
        payload = model.ask.call_args.args[1]
        self.assertEqual(payload["hypothesis"], "Claim 1")
        self.assertEqual(payload["subexpressions"][0]["operands"], [{"exact": "2507/25", "approx": "100.28"}, "100"])
        self.assertEqual(set(feedback), {"d1c"})
        checked = feedback["d1c"]["evidence"]["attempts"][0]["contrasts"]
        self.assertEqual(checked, [{"position": 2, "pair": 1, "before": "correct", "after": "correct"}])

    def test_successful_feedback_contains_all_edits_and_failed_trials_in_order(self):
        source = case(1, "wrong", [">=", "paid", "total"])
        model = Mock()
        model.ask.side_effect = [propose("compile", {"path": [4], "replacement": "True"}),
                                 propose("compile", {"path": [], "replacement": "2 * paid > total"}),
                                 propose("extract", {"facts": {"total": {"value": 90, "quote": "total was 90"}}})]
        feedback, audit = rsi_repair.review_batch(model, LAW, [source], 8)
        self.assertEqual(audit["used"], 3)
        self.assertEqual(set(feedback), {"d1c", "d1e"})
        history = feedback["d1e"]["evidence"]["attempts"]
        self.assertEqual(feedback["d1c"]["evidence"]["attempts"], history)
        self.assertEqual([attempt["kept"] for attempt in history], [False, True, True])
        self.assertEqual([attempt["after"] for attempt in history], ["wrong", "wrong", "correct"])
        self.assertEqual(history[1]["change"]["expression"]["before"], [">=", "paid", "total"])
        self.assertEqual(history[2]["change"]["facts"]["total"]["after"]["value"], 90)

    def test_budget_spills_over_to_technical_failures(self):
        cases = [case(1, "error", label=False), case(2, "abstention", [">", "paid", "total"], total=None),
                 case(3, "wrong", [">", "paid", "total"])]
        attempted = []

        def ask(prompt, payload):
            attempted.append(payload["hypothesis"])
            if payload["hypothesis"] != "Claim 1":
                return {"action": "stop", "reason": "No grounded change."}
            if attempted.count("Claim 1") < 3:
                return propose("compile", {"path": [], "replacement": "False"})
            return propose("compile", {"program": {"variables": {}, "target": "fixture", "rule": "False"}})

        model = Mock()
        model.ask.side_effect = ask
        feedback, audit = rsi_repair.review_batch(model, LAW, cases, 5)
        self.assertEqual(attempted, ["Claim 3", "Claim 2", "Claim 1", "Claim 1", "Claim 1"])
        self.assertEqual(audit["used"], 5)
        self.assertEqual(set(feedback), {"d1c"})
        self.assertEqual(audit["cases"]["2"]["stop"], "no_plausible_edit")

    def test_regression_blocks_feedback_even_if_source_case_is_corrected(self):
        source = case(1, "wrong", [">=", ["*", 2, "paid"], "total"], paid=40, text="Paid 40. Total 100.")
        control = case(2, "correct", [">=", ["*", 2, "paid"], "total"], paid=110, text="Paid 110. Total 100.")
        model = Mock()
        model.ask.return_value = propose("compile", {"path": [], "replacement": "paid < total"})
        feedback, audit = rsi_repair.review_batch(model, LAW, [source, control], 1)
        self.assertEqual(feedback, {})
        trial = audit["cases"]["1"]["attempts"][0]
        self.assertEqual(trial["after"], "correct")
        self.assertFalse(trial["kept"])
        self.assertEqual(trial["contrasts"][0]["after"], "wrong")

    def test_changed_contract_is_followed_by_a_targeted_extraction(self):
        source = case(1, "wrong", [">=", "paid", "total"])
        variables = VARS | {"adjustment": {"type": "Real", "meaning": "confirmed reduction"}}
        model = Mock()
        model.ask.side_effect = [propose("compile", {"path": [], "variables": variables,
                                                     "replacement": "paid >= total - adjustment"}),
                                 propose("extract", {"facts": {"adjustment": {"value": 90, "quote": "90"}}})]
        feedback, audit = rsi_repair.review_batch(model, LAW, [source], 2)
        self.assertEqual(audit["cases"]["1"]["attempts"][0]["after"], rsi_repair.MISSING)
        self.assertEqual(model.ask.call_args_list[1].args[1]["state"]["missing"], ["adjustment"])
        self.assertEqual(set(feedback), {"d1c", "d1e"})


if __name__ == "__main__":
    unittest.main()
