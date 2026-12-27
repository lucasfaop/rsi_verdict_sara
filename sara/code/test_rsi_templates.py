from argparse import Namespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import rsi
import rsi_compile
import rsi_templates


LAW = "The person furnished over one-half of the cost."
CLAIM = "Section 7703(b)(2) applies to Alice in 2018."
EMPTY = rsi.EMPTY_CONFIG | {"templates": []}
DRAFT = {
    "id": "household-share",
    "variables": {"paid": {"type": "Real", "meaning": "Contribution during the applicable year"},
                  "total": {"type": "Real", "meaning": "Total for the same household and period"}},
    "parameters": [], "rule": "2 * paid > total",
    "tests": [{"facts": {"paid": paid, "total": 100}, "parameters": {}, "expected": expected}
              for paid, expected in ((49, False), (50, False), (51, True), (None, None))],
}
DIAGNOSIS = {"tipo": "calculo", "etapa": "compile", "referencia": "7703(b)(2)",
             "comportamento_observado": "Included the boundary.", "evidencia": "The comparator permits equality.",
             "fundamento": LAW, "correcao_testavel": "Compare the contribution using a strict inequality.",
             "status_diagnostico": "sustentado"}


def edits(draft):
    return {"alteracoes": [], "moldes": [{"op": "upsert", "diagnosticos": ["2"], "molde": draft}]}


def catalog_config(draft=DRAFT, claim=CLAIM):
    return rsi_templates.apply_edits(EMPTY, edits(draft), {"2": DIAGNOSIS}, {"2": claim})


class TemplateTests(unittest.TestCase):
    def test_boundary_errors_block_candidate_and_routing_is_conservative(self):
        with self.assertRaisesRegex(ValueError, "Teste sintético 2"):
            catalog_config(DRAFT | {"rule": "2 * paid >= total"})
        config = catalog_config()
        catalog = rsi_templates.Catalog(config["templates"])
        self.assertEqual(catalog.bind(CLAIM)[0], "household-share")
        for claim in (CLAIM.replace("2018", "2019"), CLAIM.replace("applies to", "sets the deduction for"),
                      CLAIM + " Section 151(a) also applies.", CLAIM.replace("(b)(2)", "(b)(3)")):
            self.assertIsNone(catalog.bind(claim))

    def test_claim_amount_and_year_are_bound_at_inference(self):
        claim = "Under section 63(a), Alice's taxable income in 2017 is equal to $100."
        draft = DRAFT | {
            "variables": {"paid": DRAFT["variables"]["paid"], "year": {"type": "Int", "meaning": "Year of payment"}},
            "parameters": ["claim_amount", "claim_year"], "rule": "year == claim_year and 2 * paid == claim_amount",
            "tests": [{"facts": {"paid": paid, "year": 2017}, "parameters": {"claim_amount": 100, "claim_year": 2017},
                       "expected": expected} for paid, expected in ((50, True), (51, False))],
        }
        catalog = rsi_templates.Catalog(catalog_config(draft, claim)["templates"])
        _, program = catalog.bind(claim.replace("2017", "2019").replace("$100", "$1,200"))
        self.assertEqual(program["rule"], ["and", ["=", "year", 2019], ["=", ["*", 2, "paid"], 1200]])
        self.assertEqual(set(program["variables"]), {"paid", "year"})
        self.assertIsNone(catalog.bind(claim.replace("$100", "$100.50")))
        with self.assertRaisesRegex(ValueError, "Parâmetros"):
            catalog_config(DRAFT, claim)

    def test_overlapping_year_routes_fall_back_to_the_llm(self):
        annual = DRAFT | {
            "id": "annual-share", "parameters": ["claim_year"], "rule": "2 * paid > total and claim_year >= 2017",
            "tests": [test | {"parameters": {"claim_year": 2018}} for test in DRAFT["tests"]],
        }
        templates = catalog_config()["templates"] + catalog_config(annual)["templates"]
        catalog = rsi_templates.Catalog(templates)
        self.assertIsNone(catalog.bind(CLAIM))
        self.assertEqual(catalog.bind(CLAIM.replace("2018", "2019"))[0], "annual-share")

    def test_bad_reviewer_reference_is_repaired(self):
        bad = {"diagnosticos": {"2": DIAGNOSIS | {"referencia": "7703(b)("}}}
        valid = {"diagnosticos": {"2": DIAGNOSIS}}
        reviewer, replies = Mock(), iter([bad, valid])
        reviewer.ask.side_effect = lambda prompt, payload, *, validate: validate(next(replies))
        failures = {"2": {"regressao": False, "secoes_da_hipotese": ["7703(b)(2)"]}}
        with patch("builtins.print"):
            result, errors = rsi.request_diagnoses(reviewer, "fixture prompt", {}, failures, LAW, learn_templates=True)
        self.assertEqual(result["2"]["referencia"], "7703(b)(2)")
        self.assertEqual(len(errors), 1)
        self.assertEqual(reviewer.ask.call_args.args[1]["rejected_diagnoses"], bad)

    def test_regression_in_historical_training_pair_blocks_a_local_gain(self):
        cfg = catalog_config()
        earlier = [(dict(id="train-pos", hypothesis=CLAIM), dict(id="train-neg", hypothesis=CLAIM))]
        before = {"outcomes": ["correct", "wrong"], "template_hits": {}, "config": EMPTY}
        after = {"outcomes": ["correct", "correct"], "template_hits": {"household-share": 2}, "config": cfg}
        with tempfile.TemporaryDirectory() as tmp, patch.object(rsi, "score_attempt", side_effect=[
            before, after | {"outcomes": ["wrong", "correct"]},
        ]) as score:
            report = rsi.check_template_candidate(Path(tmp), None, earlier, {}, LAW, before, after,
                                                  compile_format="pseudocode", guard_pairs=1)
        self.assertFalse(report["accepted"])
        self.assertEqual(report["reason"], "guard_regression")
        self.assertEqual(report["guard_lost_ids"], ["train-pos"])
        self.assertEqual(score.call_args.args[2], list(earlier[0]))

    def test_unmatched_hypothesis_falls_back_to_the_llm_compiler(self):
        fake = Mock()
        fake.ask.side_effect = [{"variables": DRAFT["variables"], "rule": DRAFT["rule"], "target": "fixture"},
                                {"facts": {"paid": {"value": 51, "quote": "51"},
                                           "total": {"value": 100, "quote": "100"}}}]
        result = rsi.TemplateGuidedModel(fake, catalog_config(), "pseudocode").predict({
            "text": "Paid 51 of 100.", "hypothesis": CLAIM.replace("(b)(2)", "(b)(3)"), "statutes": LAW,
        })
        self.assertIsNone(result["template_id"])
        self.assertTrue(result["decision"])
        self.assertEqual([call.args[0] for call in fake.ask.call_args_list], [rsi_compile.PSEUDOCODE, rsi.EXTRACT])

    def test_training_learns_template_then_reuses_it_in_frozen_inference(self):
        def pair(prefix):
            return [{"id": f"{prefix}-{paid}", "text": f"Paid {paid} of 100.", "hypothesis": CLAIM}
                    for paid in (51, 50)]

        train_cases = pair("a") + pair("b")
        test_cases = pair("fixture")
        labels = {case["id"]: case["id"].endswith("51") for case in train_cases}
        requests = []

        class FakeModel:
            def __init__(self, name, **kwargs):
                self.name, self.base = name, "offline://fixture"

            def ask(self, prompt, request, *, validate=None):
                requests.append((self.name, prompt, request))
                if self.name == "reviewer":
                    return validate({"diagnosticos": {"2": DIAGNOSIS}})
                if self.name == "coder":
                    return validate(edits(DRAFT))
                if prompt == rsi_compile.PSEUDOCODE:
                    return {"variables": DRAFT["variables"], "rule": "2 * paid >= total", "target": "fixture"}
                if prompt == rsi.EXTRACT:
                    paid = int(request["text"].split()[1])
                    return {"facts": {"paid": {"value": paid, "quote": str(paid)},
                                      "total": {"value": 100, "quote": "100"}}}
                raise AssertionError(prompt)

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            args = Namespace(run_dir=folder, seed=2026, batch_size=2, validation_size=0, min_accuracy=90,
                             max_attempts=2, compile_format=None, learn_templates=True, guard_pairs=1,
                             inference_model="luna", reviewer_model="reviewer", coder_model="coder")
            original_load = rsi.load
            fixtures = {rsi.PUBLIC / "statutes.json": LAW, rsi.PRIVATE / "gold.json": {
                case["id"]: {"label": case["id"].endswith("51")} for case in test_cases}}

            def read(path):
                return fixtures[path] if path in fixtures else original_load(path)

            with patch.object(rsi, "Model", FakeModel), patch.object(rsi, "load", side_effect=read), patch("builtins.print"):
                with patch.object(rsi, "public_cases", return_value=train_cases) as cases, patch.object(
                    rsi, "training_pairs", return_value=([train_cases[:2], train_cases[2:]], labels),
                ):
                    rsi.train(args)
                    cases.assert_called_once_with("train", 176)
                self.assertEqual(sum(prompt == rsi_compile.PSEUDOCODE for _, prompt, _ in requests), 2)
                self.assertEqual(original_load(folder / "final.json")["config"], catalog_config())
                self.assertTrue(original_load(folder / "train/batch-01/attempt-02/promotion.json")["accepted"])
                self.assertEqual(rsi.test_version(folder, original_load(folder / "manifest.json"), 0)[0]["config"], EMPTY)
                requests.clear()
                args.learn_templates = None
                with patch.object(rsi, "public_cases", return_value=train_cases), patch.object(
                    rsi, "training_pairs", return_value=([train_cases[:2], train_cases[2:]], labels),
                ):
                    rsi.train(args)
                self.assertFalse(requests)
                requests.clear()
                with patch.object(rsi, "public_cases", return_value=test_cases):
                    rsi.evaluate(Namespace(run_dir=folder, checkpoint=None))
            self.assertEqual([(name, prompt) for name, prompt, _ in requests], [("luna", rsi.EXTRACT)] * 2)
            self.assertEqual(original_load(folder / "test/metrics.json")["template_uses"], 2)


if __name__ == "__main__":
    unittest.main()
