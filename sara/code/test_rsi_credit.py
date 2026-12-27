from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import rsi
import rsi_blocks
import rsi_compile
import rsi_credit
from test_rsi_rotation import BLOCK, VARIABLES, case_pair
from test_rsi_deterministic import read_total_policy


LAW = "Compare the payment to the statutory threshold."
CONTEXT = {"text": "Paid 50 of 100.", "hypothesis": "Section 10 applies.", "statutes": LAW}
PROGRAM = {"target": "payment exceeds threshold", "variables": VARIABLES, "rule": "2 * paid >= total"}
FACTS = {"facts": {"paid": {"value": 50, "quote": "50"}, "total": {"value": None, "quote": None}}}
EXTRACT = {"id": "observed-total", "stage": "extract", "when": "a total was reported", "action": "Read the observed total"}
COMPILE = {"id": "strict-boundary", "stage": "compile", "when": "a ratio is compared", "action": "Use the statutory boundary"}


class CreditTests(unittest.TestCase):
    def test_empty_catalog_and_empty_shortlist_skip_stage_review(self):
        config = rsi_blocks.EMPTY | {"guidance": [EXTRACT]}
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                base, retrieve, reviewer = Mock(), Mock(), Mock()
                base.ask.side_effect = [PROGRAM, FACTS]
                retrieve.ask.return_value = {"policy_ids": []}
                clients = {"inference": base, "retrieval": retrieve, "stage_reviewer": reviewer}
                result = rsi_credit.GuidedModel(clients, config if enabled else rsi_blocks.EMPTY, 2).predict(CONTEXT)
                self.assertEqual(base.ask.call_count, 2)
                self.assertEqual(base.ask.call_args_list[0].args[0], rsi_compile.PSEUDOCODE)
                self.assertEqual(base.ask.call_args_list[1].args[0], rsi.run.EXTRACT)
                self.assertEqual(retrieve.ask.call_count, int(enabled))
                reviewer.ask.assert_not_called()
                self.assertFalse(result["credit_comparisons"])

    def test_joint_revision_runs_solver_before_after_and_splits_credit(self):
        base, retrieve, reviewer = Mock(), Mock(), Mock()
        base.ask.side_effect = [PROGRAM, FACTS]
        retrieve.ask.side_effect = [{"policy_ids": ["block:exceeds-ratio"]}, {"policy_ids": ["guidance:observed-total"]}]
        reviewer.ask.side_effect = [
            {"edits": [{"policy_id": "block:exceeds-ratio", "find": PROGRAM["rule"],
                        "replace": "block_exceeds_ratio(paid, total, 1/2)"}]},
            {"edits": [{"policy_id": "guidance:observed-total", "facts": {"total": {"value": 100, "quote": "100"}}}]},
        ]
        clients = {"inference": base, "retrieval": retrieve, "stage_reviewer": reviewer}
        config = {"blocks": [BLOCK], "guidance": [EXTRACT]}
        with patch.object(rsi.run, "symbolic", wraps=rsi.run.symbolic) as solver:
            result = rsi_credit.GuidedModel(clients, config, 2).predict(CONTEXT)
        self.assertIs(result["decision"], False)
        self.assertEqual(solver.call_count, 2)
        self.assertEqual(base.ask.call_count, 2)
        self.assertEqual(result["credit_comparisons"][0]["before"]["status"], "abstention")
        ledger = {}
        rsi_credit.record_credit(ledger, result, False, 1, rsi_credit.DEFAULT_WEIGHTS)
        self.assertEqual({row["score"] for row in ledger.values()}, {"3/4"})
        self.assertEqual({row["accuracy_score"] for row in ledger.values()}, {"1/2"})
        self.assertEqual({row["correct_gained"] for row in ledger.values()}, {"1/2"})
        self.assertEqual(sum(row["helped"] for row in ledger.values()), 2)

    def test_changed_variable_contract_stays_provisional(self):
        base, retrieve, reviewer = Mock(), Mock(), Mock()
        original = PROGRAM | {"variables": {"paid": VARIABLES["paid"]}, "rule": "paid > 0"}
        base.ask.side_effect = [original, {"facts": FACTS["facts"] | {"total": {"value": 100, "quote": "100"}}}]
        retrieve.ask.return_value = {"policy_ids": ["guidance:strict-boundary"]}
        reviewer.ask.return_value = {"edits": [{"policy_id": "guidance:strict-boundary", "find": "paid > 0",
                                               "replace": "2 * paid > total", "variables": VARIABLES}]}
        clients = {"inference": base, "retrieval": retrieve, "stage_reviewer": reviewer}
        with patch.object(rsi.run, "symbolic", wraps=rsi.run.symbolic) as solver:
            result = rsi_credit.GuidedModel(clients, {"blocks": [], "guidance": [COMPILE]}, 2).predict(CONTEXT)
        self.assertEqual(solver.call_count, 1)
        self.assertIsNone(result["credit_comparisons"][0]["before"])
        ledger = {}
        rsi_credit.record_credit(ledger, result, False, 1, rsi_credit.DEFAULT_WEIGHTS)
        row = next(iter(ledger.values()))
        self.assertEqual((row["score"], row["provisional_score"], row["uses"]), ("0", "1", 1))
        self.assertEqual(row["accuracy_score"], "0")

    def test_unretrieved_policy_or_bad_quote_never_becomes_applied(self):
        for edit in ({"policy_id": "guidance:missing", "facts": {}},
                     {"policy_id": "guidance:observed-total", "facts": {"total": {"value": 99, "quote": "99"}}}):
            with self.subTest(edit=edit):
                base, retrieve, reviewer = Mock(), Mock(), Mock()
                base.ask.side_effect = [PROGRAM, FACTS]
                retrieve.ask.return_value = {"policy_ids": ["guidance:observed-total"]}
                reviewer.ask.return_value = {"edits": [edit]}
                model = rsi_credit.GuidedModel({"inference": base, "retrieval": retrieve, "stage_reviewer": reviewer},
                                               {"blocks": [], "guidance": [EXTRACT]}, 2)
                result = model.predict(CONTEXT)
                self.assertIsNone(result["decision"])
                self.assertFalse(result["stages"]["extract"]["applied"])
                self.assertTrue(result["stages"]["extract"]["error"])

    def test_aggregator_counts_distinct_pairs_and_checks_stage(self):
        inputs = {key: {"pair": pair, "sections": [section], "basis": "", "stage": stage}
                  for key, pair, section, stage in (("s1", 1, "10", "compile"), ("s2", 1, "10", "compile"),
                                                   ("d3", 2, "20", "compile"), ("d4", 3, "40", "extract"))}
        item = {"stage": "compile", "intervention": "use a ratio", "conditions": "same units", "evidence": ["s1", "s2", "d3"]}
        review = rsi_credit.consolidate({"interventions": [item]}, inputs)
        self.assertEqual(review["g1"]["support_pairs"], 2)
        self.assertEqual(review["g1"]["provisions"], ["10", "20"])
        with self.assertRaises(ValueError):
            rsi_credit.consolidate({"interventions": [item | {"evidence": ["s1", "d4"]}]}, inputs)

    def test_final_prunes_unused_and_negative_policy_versions(self):
        old = rsi_credit.receipt("guidance:observed-total", EXTRACT)
        worse = {"credit_comparisons": [{"policies": [old], "before": {"status": "decided", "decision": True},
                                         "after": {"status": "decided", "decision": False}}]}
        ledger = {}
        rsi_credit.record_credit(ledger, worse, True, 1, rsi_credit.DEFAULT_WEIGHTS | {"wrong": -5})
        self.assertEqual(next(iter(ledger.values()))["score"], "-6")
        config = {"blocks": [BLOCK], "guidance": [EXTRACT]}
        self.assertEqual(rsi_credit.prune(config, ledger, 3, final=False)[0], config)
        final, removed = rsi_credit.prune(config, ledger, 3, final=True)
        self.assertEqual(final, rsi_blocks.EMPTY)
        self.assertEqual({item["reason"] for item in removed}, {"unused", "negative_accuracy"})
        self.assertNotEqual(old["version"], rsi_credit.receipt(old["id"], EXTRACT | {"action": "different"})["version"])

    def test_positive_weighted_balance_cannot_hide_an_accuracy_loss(self):
        policy = rsi_credit.receipt("guidance:observed-total", EXTRACT)
        config = {"blocks": [], "guidance": [EXTRACT]}
        ledger = {}
        abstention = {"status": "abstention", "decision": None}
        before = ({"status": "decided", "decision": False}, {"status": "error", "decision": None},
                  {"status": "decided", "decision": True})
        for pair, original in enumerate(before, 1):
            result = {"credit_comparisons": [{"policies": [policy], "before": original, "after": abstention}]}
            rsi_credit.record_credit(ledger, result, True, pair, rsi_credit.DEFAULT_WEIGHTS)
            if pair == 2:
                row = next(iter(ledger.values()))
                self.assertEqual((row["score"], row["accuracy_score"]), ("2", "0"))
        row = next(iter(ledger.values()))
        self.assertEqual((row["score"], row["accuracy_score"], row["correct_lost"]), ("1/2", "-1", "1"))
        kept, removed = rsi_credit.prune(config, ledger, 3, final=False)
        self.assertEqual(kept, rsi_blocks.EMPTY)
        self.assertEqual(removed, [policy | {"reason": "negative_accuracy"}])

    def test_frozen_catalog_predating_accuracy_selection_can_still_be_evaluated(self):
        current = rsi.engine(compile_format="pseudocode", rotate=True, credit=True)
        previous = {key: value for key, value in current.items() if key != "credit_inference"}
        previous["rsi_credit.py"] = next(iter(rsi.LEGACY_CREDIT_INFERENCE))
        options = {"scoped": True, "compile_format": "pseudocode", "rotate": True, "credit": True}
        self.assertTrue(rsi.same_inference(previous, **options))
        self.assertFalse(rsi.same_inference(previous | {"rsi_credit.py": "unknown"}, **options))
        self.assertFalse(rsi.same_inference(current | {"credit_inference": "changed"}, **options))

    def test_coder_group_keeps_valid_edits_when_another_edit_fails(self):
        coder = Mock()
        valid = read_total_policy()
        invalid = read_total_policy("recorded ", "invalid")
        invalid["tests"] = []
        proposal = {"status": "proposed", "reason": "Use the verified amount", "policy_id": None}
        first = {"op": "upsert", "evidence": ["g1"], "policy": valid}
        broken = {"op": "upsert", "evidence": ["g1"], "policy": invalid}
        coder.ask.side_effect = [proposal | {"changes": [first, broken]}, proposal | {"changes": [broken]}]
        config, decision = rsi.code_group(coder, "g1", {"stage": "extract"}, LAW, rsi_blocks.EMPTY)
        self.assertEqual(config["guidance"], [valid])
        self.assertEqual(decision["changes"], [first])
        self.assertEqual(len(decision["errors"]), 2)
        self.assertEqual(coder.ask.call_args.args[1]["catalog"][0]["id"], valid["id"])

    def test_final_validation_measures_an_older_policy_that_never_applied(self):
        policy = read_total_policy()
        config = {"blocks": [], "guidance": [policy]}
        earlier, last = case_pair(10), case_pair(40)
        inference = Mock()

        def answer(prompt, request):
            if prompt == rsi_compile.PSEUDOCODE:
                return PROGRAM | {"rule": "2 * paid > total"}
            paid = int(request["text"].split()[1])
            return {"facts": {"paid": {"value": paid, "quote": str(paid)}, "total": {"value": None, "quote": None}}}

        inference.ask.side_effect = answer
        clients = {"inference": inference, "eligibility": Mock()}
        labels = {case["id"]: case["id"].endswith("51") for case in earlier}
        pairs = dict.fromkeys(labels, 1)
        ledger = {}
        with TemporaryDirectory() as tmp, patch("builtins.print"):
            folder = Path(tmp)
            active, pending = rsi.close_credit(folder, [earlier, last], 1, labels, pairs, LAW, clients, config,
                                               config, ledger, {}, rsi_credit.DEFAULT_WEIGHTS, 0)
            report = rsi.load(folder / "train/final-validation/report.json")
        self.assertEqual(active, config)
        self.assertFalse(pending)
        self.assertEqual(report["recent"], [])
        self.assertEqual(report["previously_unused"], ["guidance:observed-total"])
        self.assertEqual(next(iter(ledger.values()))["accuracy_score"], "2")

    def test_train_validates_new_policies_and_preserves_untried_candidates(self):
        pairs = [case_pair(ref) for ref in (*range(10, 17), 40)]
        batches = [[case for pair in pairs[:-1] for case in pair], pairs[-1]]
        cases = batches[0] + batches[1]
        labels = {case["id"]: case["id"].endswith("51") for case in cases}
        official = case_pair(50)
        events, reviewed = [], []
        learned = read_total_policy()
        unused = read_total_policy("recorded ", "unused")

        class FakeModel:
            def __init__(self, name, **kwargs):
                self.name, self.base = name, "offline://credit"

            def ask(self, prompt, request, *, validate=None):
                events.append((self.name, request.get("hypothesis")))
                if self.name == "reviewer":
                    reviewed.append(request["hypothesis"])
                    assert request["status"] == "abstention" and "successful_programs" not in request
                    return {"action": "patch", "stage": "extract", "finding": "Read the qualifying total",
                            "conditions": "Use the same period", "basis": LAW,
                            "edit": {"facts": {"total": {"value": 100, "quote": "100"}}}}
                if self.name == "aggregator":
                    assert len(request["feedback"]) == 1
                    assert next(iter(request["feedback"].values()))["evidence"]["after"] == "correct"
                    return validate({"interventions": [{"stage": "extract", "intervention": "Read the total",
                                                        "conditions": "Use the same period", "evidence": list(request["feedback"])}]})
                if self.name == "coder":
                    assert request["group"] == "g1"
                    evidence = request["aggregated_evidence"]
                    assert evidence["support_pairs"] == 1
                    assert len(next(iter(evidence["verified_repairs"].values()))["sequence"]) == 1
                    return {"status": "proposed", "reason": "Grounded in the observed total", "policy_id": None,
                            "changes": [{"op": "upsert", "policy": item, "evidence": ["g1"]}
                                        for item in (learned, unused)]}
                assert self.name == "luna"
                if prompt == rsi_compile.PSEUDOCODE:
                    return PROGRAM | {"rule": "2 * paid > total"}
                paid = int(request["text"].split()[1])
                missing = (any(f"Section {ref}" in request["hypothesis"] for ref in (40, 50))
                           or (request["hypothesis"] == "Section 10 applies." and paid == 51))
                total = None if missing else 100
                return {"facts": {"paid": {"value": paid, "quote": str(paid)}, "total": {"value": total, "quote": "100"}}}

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            args = Namespace(run_dir=folder, seed=2026, batches=2, evaluations=2, inference_model="luna", reviewer_model="reviewer",
                             coder_model="coder", aggregator_model="aggregator", reward_correct=1, penalty_wrong=-2,
                             penalty_abstention=-0.5, penalty_error=-1,
                             min_credit_pairs=3, review_budget=12, eligibility_model=None, final_validation_size=0)
            read = rsi.load
            fixtures = {rsi.PUBLIC / "statutes.json": LAW, rsi.PRIVATE / "gold.json": {
                case["id"]: {"label": case["id"].endswith("51")} for case in official}}

            def load(path):
                return fixtures[path] if path in fixtures else read(path)

            with patch.object(rsi, "Model", FakeModel), patch.object(rsi, "load", side_effect=load), patch("builtins.print"):
                with patch.object(rsi, "public_cases", return_value=cases) as source, patch.object(
                    rsi, "training_pairs", return_value=(pairs, labels),
                ), patch.object(rsi, "rotation_batches", return_value=batches):
                    rsi.train_credit(args)
                    source.assert_called_once_with("train", 176)
                    self.assertEqual(reviewed, ["Section 10 applies."])
                    self.assertEqual(read(folder / "train/round-02/repairs.json")["audit"]["used"], 1)
                    self.assertLess(events.index(("coder", None)), events.index(("luna", "Section 40 applies.")))
                    self.assertEqual(events.count(("luna", "Section 40 applies.")), 4)
                    events.clear()
                    rsi.train_credit(args)
                    self.assertFalse(events)
                final = read(folder / "final.json")
                self.assertEqual(final["config"], {"blocks": [], "guidance": [learned]})
                self.assertEqual(final["pending"]["guidance:unused"]["status"], "pending_no_trigger")
                report = read(folder / "train/final-validation/report.json")
                self.assertEqual(report["compared_cases"], 1)
                self.assertTrue(set(report["cases"]).isdisjoint(case["id"] for case in official + batches[1]))
                ledger = read(folder / "credit.json")
                self.assertEqual(next(iter(ledger.values()))["score"], "9/2")
                self.assertEqual(next(iter(ledger.values()))["accuracy_score"], "3")
                with patch.object(rsi, "public_cases", return_value=official) as test_cases:
                    rsi.evaluate(Namespace(run_dir=folder, checkpoint=None))
                    test_cases.assert_called_once_with("test", 100)
                self.assertEqual([role for role, _ in events], ["luna"] * 4)
                self.assertEqual(read(folder / "test/metrics.json")["policy_uses"], {"guidance:observed-total": 2})


if __name__ == "__main__":
    unittest.main()
