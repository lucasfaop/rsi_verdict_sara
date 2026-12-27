from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import rsi
import rsi_blocks
import rsi_compile


LAW = "Use the share strictly above the statutory ratio."
BLOCK = {
    "id": "exceeds-ratio", "description": "Compare a part to a ratio of the whole",
    "parameters": [{"name": name, "type": "Real"} for name in ("part", "whole", "ratio")],
    "result": "Bool", "rule": "part > whole * ratio",
    "tests": [{"args": [paid, 100, 0.5], "expected": outcome} for paid, outcome in ((50, False), (51, True))],
}
VARIABLES = {name: {"type": "Real", "meaning": name} for name in ("paid", "total")}


def case_pair(reference):
    return [{"id": f"{reference}-{value}", "hypothesis": f"Section {reference} applies.",
             "text": f"Paid {value} of 100."} for value in (51, 50)]


class RotationTests(unittest.TestCase):
    def test_distributes_whole_pairs_and_keeps_repeated_sections_together(self):
        pairs = [case_pair(reference) for reference in (10, 11, 10, 12, 13)]
        pairs[2] = [case | {"id": "other-" + case["id"]} for case in pairs[2]]
        batches = rsi.rotation_batches(pairs, 3, 2026)
        self.assertEqual(sorted(map(len, batches)), [2, 4, 4])
        self.assertEqual(sum(any("Section 10 " in c["hypothesis"] for c in batch) for batch in batches), 1)
        all_ids = [case["id"] for batch in batches for case in batch]
        self.assertEqual(len(set(all_ids)), 10)

    def test_portable_block_reuses_program_for_different_references(self):
        edit = {"op": "upsert", "kind": "block", "item": BLOCK, "evidence": ["s1"]}
        config = rsi_blocks.apply_edits(rsi_blocks.EMPTY, {"changes": [edit]}, {"s1": {"compile"}})
        library = rsi_blocks.Library(config)
        for target in ("Under section 10.", "Under section 501."):
            program, used = library.compile({"variables": VARIABLES, "target": target,
                                             "rule": "block_exceeds_ratio(paid, total, 1 / 2)"})
            self.assertEqual(program["rule"], [">", "paid", ["*", "total", ["/", 1, 2]]])
            self.assertEqual(set(program["variables"]), {"paid", "total"})
            self.assertEqual(used, ["exceeds-ratio"])
        for source in ("block_exceeds_ratio(paid, total, True)", "block_exceeds_ratio(paid, total)",
                       "block_unknown(paid)", "block_exceeds_ratio(_rsi_result, total, 1 / 2)"):
            with self.subTest(source=source), self.assertRaises(ValueError):
                library.compile({"variables": VARIABLES, "target": "fixture", "rule": source})
        with self.assertRaisesRegex(ValueError, "Teste 1 falhou"):
            wrong = BLOCK | {"rule": "part >= whole * ratio"}
            rsi_blocks.apply_edits(rsi_blocks.EMPTY, {"changes": [edit | {"item": wrong}]}, {"s1": {"compile"}})

    def test_success_review_requires_evidence_from_its_own_trace(self):
        trace = {"text": "Paid 51.", "program": {"variables": VARIABLES, "rule": [">", ["*", 2, "paid"], "total"]},
                 "facts": {"paid": {"value": 51, "quote": "51"}, "total": {"value": None, "quote": ""}}}
        pattern = {"etapa": "compile", "padrao": "Scale a contribution", "limites": "Amounts use the same units",
                   "evidencia": ["*", 2, "paid"]}
        response = {"diagnosticos": {}, "padroes": {"s1": pattern}}
        self.assertEqual(rsi.validate_rotation_review(response, {}, {"s1": trace}, LAW)["patterns"], response["padroes"])
        for patch_item in ({"evidencia": ["*", 3, "paid"]}, {"etapa": "extract", "evidencia": "total"},
                           {"limites": "This is specific to section 10."}):
            with self.subTest(patch_item=patch_item), self.assertRaises(ValueError):
                rsi.validate_rotation_review(response | {"padroes": {"s1": pattern | patch_item}}, {}, {"s1": trace}, LAW)

    def test_four_rounds_promote_on_next_batch_and_resume_from_frozen_winner(self):
        batches = [case_pair(ref) for ref in (10, 20, 30)]
        train_cases = [case for batch in batches for case in batch]
        labels = {case["id"]: case["id"].endswith("51") for case in train_cases}
        official_fixture = case_pair(40)
        review_sources, coder_sources, events = [], [], []

        class FakeModel:
            def __init__(self, name, **kwargs):
                self.name, self.base = name, "offline://rotation"

            def ask(self, prompt, request, *, validate=None):
                if self.name == "reviewer":
                    successes = request["successful_programs"]
                    review_sources.append({item["hypothesis"] for item in successes.values()})
                    selected = {
                        "s1": {"etapa": "compile", "padrao": "Scale the contribution for comparison",
                               "limites": "Match units before comparison", "evidencia": ["*", 2, "paid"]}
                    } if len(review_sources) == 1 else {
                        "s1": {"etapa": "extract", "padrao": "Read the reported total for the period",
                               "limites": "Use an observed total", "evidencia": "total"}
                    } if len(review_sources) == 2 else {}
                    return validate({"padroes": selected, "diagnosticos": {key: {
                        "tipo": "calculo", "etapa": "compile", "referencia": failed["secoes_da_hipotese"][0],
                        "comportamento_observado": "Permits equality", "evidencia": "The comparison is inclusive",
                        "fundamento": LAW, "correcao_testavel": "Use strict comparison", "status_diagnostico": "sustentado",
                    } for key, failed in request["failed_cases"].items()}})
                if self.name == "coder":
                    assert set(request["successes"]) == {"s1"}
                    assert set(request["successes"]["s1"]) == {"etapa", "padrao", "limites"}
                    self_cases = review_sources[-1]
                    coder_sources.append(self_cases)
                    events.append(("coder", tuple(sorted(self_cases))))
                    if len(coder_sources) == 1:
                        return validate({"changes": [{"op": "upsert", "kind": "block", "item": BLOCK, "evidence": ["s1"]}]})
                    if len(coder_sources) == 2:
                        return validate({"changes": [{"op": "upsert", "kind": "guidance", "evidence": ["s1"], "item": {
                            "id": "bad-policy", "stage": "extract", "when": "a total is present", "action": "omit the total",
                        }}]})
                    return validate({"changes": []})
                events.append(("inference", request["hypothesis"]))
                if prompt.startswith(rsi_compile.PSEUDOCODE.split("Write rule", 1)[0]):
                    rule = "block_exceeds_ratio(paid, total, 1 / 2)" if "block_exceeds_ratio" in prompt else "2 * paid >= total"
                    return {"target": request["hypothesis"], "variables": VARIABLES, "rule": rule}
                paid = int(request["text"].split()[1])
                total = None if "omit the total" in prompt else 100
                return {"facts": {"paid": {"value": paid, "quote": str(paid)}, "total": {"value": total, "quote": "100"}}}

        with TemporaryDirectory() as temp:
            folder = Path(temp)
            args = Namespace(run_dir=folder, seed=2026, batches=3, evaluations=4,
                             inference_model="luna", reviewer_model="reviewer", coder_model="coder")
            read = rsi.load
            fixtures = {rsi.PUBLIC / "statutes.json": LAW, rsi.PRIVATE / "gold.json": {
                case["id"]: {"label": case["id"].endswith("51")} for case in official_fixture}}

            def load(path):
                return fixtures[path] if path in fixtures else read(path)

            with patch.object(rsi, "Model", FakeModel), patch.object(rsi, "load", side_effect=load), patch("builtins.print"):
                with patch.object(rsi, "public_cases", return_value=train_cases) as cases, patch.object(
                    rsi, "training_pairs", return_value=(batches, labels),
                ), patch.object(rsi, "rotation_batches", return_value=batches):
                    rsi.train_rotating(args)
                    cases.assert_called_once_with("train", 176)
                    self.assertEqual(review_sources, [{f"Section {ref} applies."} for ref in (10, 20, 30)])
                    self.assertEqual(coder_sources, review_sources[:2])
                    self.assertLess(events.index(("coder", ("Section 10 applies.",))),
                                    events.index(("inference", "Section 20 applies.")))
                    self.assertLess(events.index(("coder", ("Section 20 applies.",))),
                                    events.index(("inference", "Section 30 applies.")))
                    events.clear()
                    rsi.train_rotating(args)
                    self.assertFalse(events)
                rounds = [read(folder / f"train/round-{number:02d}/update.json") for number in range(1, 5)]
                self.assertEqual([step["batch"] for step in rounds], [1, 2, 3, 1])
                self.assertEqual([step["promoted"] for step in rounds], [False, True, False, False])
                self.assertEqual(rounds[1]["changed_block_hits"], {"exceeds-ratio": 2})
                self.assertEqual(rounds[2]["lost"], 2)
                self.assertFalse(read(folder / "final.json")["config"]["guidance"])
                with patch.object(rsi, "public_cases", return_value=official_fixture) as cases:
                    rsi.evaluate(Namespace(run_dir=folder, checkpoint=None))
                    cases.assert_called_once_with("test", 100)
                self.assertTrue(all(role == "inference" for role, _ in events))
                self.assertEqual(read(folder / "test/metrics.json")["block_hits"], {"exceeds-ratio": 2})


if __name__ == "__main__":
    unittest.main()
