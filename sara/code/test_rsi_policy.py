import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import rsi
import rsi_policy


def policy(name, *, reference="7703(b)(2)", reach="exato", stage="compile", **extra):
    return {"id": name, "escopo": {"referencias": [reference], "alcance": reach},
            "etapa": stage, "quando": "the provision applies", "acao": f"Use statute guidance {name}.", **extra}


class PolicyTests(unittest.TestCase):
    def test_scoped_prompts_preserve_other_requests_and_apply_multiple_citations(self):
        original = {"hypothesis": "§ 7703 (b)(2) and section 151(a)."}
        catalog = [policy("cost"), policy("income", reference="151", reach="descendentes"),
                   policy("parent-only", reference="7703(b)"),
                   policy("amount", stage="extract", predicados=["ratio"])]
        config = rsi_policy.validate_config(rsi.EMPTY_CONFIG | {"policies": catalog})
        prompt, ids = rsi_policy.render_prompt(rsi.COMPILE, "compile", config, original)
        self.assertEqual(ids, ["cost", "income"])
        self.assertIn("Use statute guidance cost.", prompt)
        self.assertEqual(rsi_policy.render_prompt(rsi.EXTRACT, "extract", config, original), (rsi.EXTRACT, []))
        self.assertEqual(rsi_policy.render_prompt(rsi.EXTRACT, "extract", config,
                                                  original | {"variables": {"ratio": {}}})[1], ["amount"])
        self.assertEqual(rsi_policy.render_prompt(rsi.COMPILE, "compile", config,
                                                  {"hypothesis": "Section 63(a)."}), (rsi.COMPILE, []))

    def test_edits_require_supported_scope_and_preserve_unrelated_policies(self):
        unrelated = policy("other", reference="151(a)")
        config = rsi_policy.validate_config(rsi.EMPTY_CONFIG | {"policies": [unrelated]})
        diagnoses = {"1": {"secoes_da_hipotese": ["7703(b)(2)"], "etapa": "compile"}}
        patch_body = {"alteracoes": [{"op": "upsert", "politica": policy("cost"), "diagnosticos": ["1"]}]}
        updated = rsi_policy.apply_edits(config, patch_body, diagnoses)
        self.assertEqual(updated["policies"], [unrelated, policy("cost")])
        self.assertEqual(config["policies"], [unrelated])
        with self.assertRaisesRegex(ValueError, "escopo"):
            rsi_policy.apply_edits(config, {"alteracoes": [{"op": "remove", "id": "other", "diagnosticos": ["1"]}]}, diagnoses)
        wider = policy("cost") | {"escopo": {"referencias": ["7703(b)(2)", "151(a)"], "alcance": "exato"}}
        with self.assertRaisesRegex(ValueError, "escopo"):
            rsi_policy.apply_edits(config, {"alteracoes": [{"op": "upsert", "politica": wider, "diagnosticos": ["1"]}]}, diagnoses)
        with self.assertRaises(ValueError):
            rsi_policy.apply_edits(config, patch_body, {})

    def test_templates_are_typed_and_catalog_has_no_count_limit(self):
        good = {"tipos": {"ratio": "Real"}, "regra": [">", ["*", 2, "ratio"], 1]}
        rsi_policy.validate_template(good)
        for bad in (True, ["+ ", "ratio", 1], ["=", "ratio"], ["and", "ratio", True]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                rsi_policy.validate_template(good | {"regra": bad})
        cfg = rsi_policy.validate_config(rsi.EMPTY_CONFIG | {"policies": [policy(f"rule-{n}") for n in range(120)]})
        self.assertEqual(len(rsi_policy.render_prompt(rsi.COMPILE, "compile", cfg,
                                                     {"hypothesis": "Section 7703(b)(2)."})[1]), 120)

    def test_reviewer_accepts_multiple_references_in_one_diagnosis(self):
        law = "The rule applies to the requested provision."
        failures = {"1": {"regressao": False, "secoes_da_hipotese": ["68(b)(1)(a)"]}}
        finding = {"tipo": "interpretacao", "etapa": "compile", "comportamento_observado": "Missing dependency",
                   "evidencia": "The compiled expression omits the condition.", "fundamento": law,
                   "correcao_testavel": "Include the relevant dependency.", "status_diagnostico": "sustentado"}
        for references in ("68(b)(1)(A); 2(a)(2)(A)", ["§ 68(b)(1)(A)", "section 2(a)(2)(A)"]):
            result = rsi_policy.validate_diagnoses({"diagnosticos": {"1": finding | {"referencia": references}}}, failures, law)
            self.assertEqual(result["1"]["referencia"], "68(b)(1)(a); 2(a)(2)(a)")

    def test_reference_split_preserves_inciso_e(self):
        self.assertEqual(rsi_policy.diagnostic_references("152(d)(2)(E)"), "152(d)(2)(e)")
        for references in ("152(d)(2)(E); 2(a)(2)(A)", "152(d)(2)( e ) e § 2(a)(2)(A)",
                           "section 152(d)(2)(e) and section 2(a)(2)(A)"):
            with self.subTest(references=references):
                self.assertEqual(rsi_policy.diagnostic_references(references), "152(d)(2)(e); 2(a)(2)(a)")
        with self.assertRaises(ValueError):
            rsi_policy.diagnostic_references("152(d)(2)(")

    def test_model_policy_ids_and_stages_are_normalized(self):
        key = "Explicit_Maintenance_Share_For_The_Applicable_Household_Cost_Provision"
        validated = rsi_policy.validate_policy(policy(key, stage=" Compile "))
        self.assertEqual(validated["id"], key.lower().replace("_", "-"))
        self.assertEqual(validated["etapa"], "compile")

    def test_malformed_coder_request_is_repaired_or_keeps_the_input(self):
        diagnosed = {"1": {"secoes_da_hipotese": ["7703(b)(2)"], "etapa": "compile"}}
        invalid = {"alteracoes": [{"op": "upsert", "politica": policy("cost", stage="solver"), "diagnosticos": ["1"]}]}
        valid = {"alteracoes": [{"op": "upsert", "politica": policy("cost"), "diagnosticos": ["1"]}]}

        for correction, expected in ((valid, [policy("cost")]), (invalid, [])):
            with self.subTest(correction=correction):
                replies = iter((invalid, correction))
                requests = []

                def ask(prompt, request, *, validate):
                    requests.append(request)
                    return validate(next(replies))

                with patch("builtins.print"), patch.object(rsi.Model, "ask", side_effect=ask) as mock:
                    edits, config, errors = rsi.request_policy_edits(rsi.Model("coder"), {}, rsi.EMPTY_CONFIG, diagnosed)
                self.assertEqual(mock.call_count, 2)
                self.assertEqual(config["policies"], expected)
                self.assertIn("alteracoes[0].politica: etapa", requests[1]["validation_error"])
                self.assertEqual(requests[1]["rejected_proposal"], invalid)
                self.assertEqual(len(errors), 1 if expected else 2)
                self.assertEqual(edits, valid if expected else {"alteracoes": []})

    def test_review_fix_resumes_only_compatible_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            current = {"engine": rsi.engine(), "seed": 2026}
            first, *_, previous = rsi.REVIEW_VALIDATION_PREDECESSORS
            saved = current | {"engine": current["engine"] | first}
            rsi.write(folder / "manifest.json", saved)
            rsi.write(folder / "resume-engine.json", current["engine"] | previous)
            self.assertEqual(rsi.training_manifest(folder, current), saved)
            self.assertEqual(rsi.load(folder / "manifest.json"), saved)
            self.assertEqual(rsi.load(folder / "resume-engine.json"), current["engine"])
            with self.assertRaisesRegex(ValueError, "configuração mudou"):
                rsi.training_manifest(folder, current | {"seed": 2})

    def test_training_pairs_balance_each_block(self):
        pairs, labels = rsi.training_pairs(rsi.public_cases("train", 176))
        random.Random(2026).shuffle(pairs)
        for block, size in ((pairs[:30], 60), (pairs[30:60], 60), (pairs[60:], 56)):
            cases = [case["id"] for pair in block for case in pair]
            self.assertEqual(len(cases), size)
            self.assertEqual(sum(labels[key] for key in cases), size // 2)
        self.assertEqual(len({case["id"] for pair in pairs for case in pair}), 176)

    def test_validation_can_veto_a_local_winner(self):
        initial, proposal = rsi.EMPTY_CONFIG, rsi.EMPTY_CONFIG | {"policies": [policy("cost")]}
        local_best = {"best_attempt": 2, "metrics": rsi.metrics(["correct", "correct"]), "config": proposal}
        baseline = rsi.metrics(["correct", "wrong"])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            rsi.write(folder / "attempt-01/evaluation.json", {"metrics": baseline})
            reserved = [{"id": "validation-fixture"}]
            with patch.object(rsi, "score_attempt", side_effect=[{"metrics": baseline}, {"metrics": rsi.metrics(["wrong", "wrong"])}]):
                vetoed = rsi.promote(folder, folder / "validation", None, reserved, {}, "", initial, local_best)
            self.assertFalse(vetoed["promoted"])
            self.assertEqual(vetoed["config"], initial)
            self.assertEqual((vetoed["best_attempt"], vetoed["selected_attempt"]), (2, 1))
            with patch.object(rsi, "score_attempt", return_value={"metrics": baseline}):
                accepted = rsi.promote(folder, folder / "validation", None, reserved, {}, "", initial, local_best)
            self.assertTrue(accepted["promoted"])
            self.assertEqual(accepted["config"], proposal)

    def test_default_promotes_local_winner_without_validation_calls(self):
        initial = rsi.EMPTY_CONFIG
        proposal = initial | {"policies": [policy("cost")]}
        local_best = {"best_attempt": 2, "metrics": rsi.metrics(["correct"]), "config": proposal}
        with tempfile.TemporaryDirectory() as tmp, patch.object(rsi, "score_attempt") as score:
            folder = Path(tmp)
            selected = rsi.promote(folder, folder / "validation", None, [], {}, "", initial, local_best)
            score.assert_not_called()
            self.assertFalse((folder / "validation").exists())
        self.assertTrue(selected["promoted"])
        self.assertEqual(selected["selected_attempt"], 2)
        self.assertEqual(selected["config"], proposal)


if __name__ == "__main__":
    unittest.main()
