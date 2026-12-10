"""方法回归测试只使用合成数据，不访问数据库或模型服务。"""
import copy
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_pipeline as ev


def turn(role, text, *ids):
    return {"role": role, "text": text, "grounded_persona_ids": list(ids)}


def fixture():
    return {"user_personas": [{"id": "p", "fact": "ORACLE_FACT"}], "turns": [
        turn("user", "FIRST_USER"), turn("assistant", "ANSWER_ONE", "p"),
        turn("user", "SOURCE_USER", "p"), turn("assistant", "ANSWER_TWO", "p"),
        turn("user", "LAST_USER"), turn("assistant", "ANSWER_THREE", "p")]}


def recording_ranker():
    calls = []

    def rank(query, bank, k):
        calls.append((query, [row["content"] for row in bank]))
        return [row["id"] for row in bank[:k]]

    return calls, rank


class EvidenceBoundaryTest(unittest.TestCase):
    def test_empty_bank_read_before_write_and_session_reset(self):
        calls, rank = recording_ranker()
        sessions = [fixture(), fixture()]
        result = ev.chronological_replay(sessions, rank, 5, lambda _: True)
        self.assertEqual(calls, [("FIRST_USER", []), ("SOURCE_USER", ["FIRST_USER"]),
                                 ("LAST_USER", ["FIRST_USER", "SOURCE_USER"])] * 2)
        self.assertEqual((result["references"], result["with_candidate_evidence"], result["hits"]), (6, 2, 2))
        self.assertEqual(result["without_candidate_evidence"], 4)

    def test_gold_answer_edit_cannot_change_probe_or_replay(self):
        original = fixture()
        edited = copy.deepcopy(original)
        for row in edited["turns"][1::2]:
            row["text"] = "ORACLE_FACT gold answer injection"
        for experiment in (ev.labeled_probe, lambda s, r, k: ev.chronological_replay(s, r, k, lambda _: True)):
            a, ra = recording_ranker()
            b, rb = recording_ranker()
            self.assertEqual(experiment([original], ra, 1), experiment([edited], rb, 1))
            self.assertEqual(a, b)
            self.assertEqual([q for q, _ in a], ["FIRST_USER", "SOURCE_USER", "LAST_USER"])

    def test_missing_catalog_id_stays_in_denominator(self):
        s = fixture()
        s["turns"][1]["grounded_persona_ids"] = ["unknown-id"]
        _, rank = recording_ranker()
        result = ev.labeled_probe([s], rank, 5)
        self.assertEqual((result["references"], result["with_candidate_evidence"], result["hits"]), (3, 2, 2))

    def test_skipped_source_never_available(self):
        _, rank = recording_ranker()
        result = ev.chronological_replay([fixture()], rank, 5, lambda text: text != "SOURCE_USER")
        self.assertEqual(result["hits_per_reference"], 0)
        self.assertIsNone(result["hits_per_available_reference"])
        self.assertEqual(result["stored_user_turns"], 2)

    def test_order_mismatch_rejected(self):
        s = fixture()
        s["turns"][0]["role"] = "assistant"
        with self.assertRaises(ValueError):
            ev.chronological_replay([s], recording_ranker()[1], 5, lambda _: True)

    def test_unmeasured_not_zero_and_no_seed_training_or_transcript_in_report(self):
        with tempfile.TemporaryDirectory() as temp:
            data = Path(temp)
            (data / "test.jsonl").write_text(json.dumps({"text": "PRIVATE_CANARY", "label": "skip"}),
                                             encoding="utf-8", newline="\n")
            (data / "dulemon_eval_sessions.jsonl").write_text(json.dumps(fixture()), encoding="utf-8", newline="\n")
            with patch.object(ev, "MemoryGateClassifier", side_effect=AssertionError("missing model instantiated")):
                first = ev.evaluate(data, data / "absent.joblib")
                second = ev.evaluate(data, data / "absent.joblib")
            self.assertEqual(first, second)
            for field in [*first["product_outcomes"].values(), first["gate_classification"]["lr_tau_045"],
                          first["retrieval_diagnostics"]["local_bge_torch"],
                          first["retrieval_diagnostics"]["hash_512"]["empty_bank_replay"]["store_lr_forwarded_user_turns"]]:
                self.assertEqual(field["status"], "not_measured")
                self.assertIsNone(field["value"])
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                ev.write_report(first, None)
            payload = stdout.getvalue()
            for token in ("PRIVATE_CANARY", "ANSWER_ONE", "FIRST_USER", "ORACLE_FACT", temp):
                self.assertNotIn(token, payload)
            dest = data / "fresh.json"
            ev.write_report(first, dest)
            self.assertEqual(dest.read_bytes(), payload.encode("utf-8"))
            with self.assertRaises(FileExistsError):
                ev.write_report({}, dest)
            self.assertEqual(dest.read_bytes(), payload.encode("utf-8"))

    def test_default_cli_uses_current_run_and_stdout(self):
        stdout = io.StringIO()
        with patch.object(sys, "argv", ["eval_pipeline.py"]), patch.object(
            ev, "evaluate", return_value={"schema": "from_this_run"}
        ) as evaluate, redirect_stdout(stdout):
            ev.main()
        evaluate.assert_called_once()
        self.assertEqual(json.loads(stdout.getvalue()), {"schema": "from_this_run"})

    def test_string_tag_is_not_scored_as_individual_characters(self):
        s = fixture()
        s["turns"][1]["grounded_persona_ids"] = "p"
        with self.assertRaises(ValueError):
            ev.labeled_probe([s], recording_ranker()[1], 5)

    def test_historical_directory_is_reserved(self):
        with self.assertRaises(ValueError):
            ev.write_report({}, ev.HERE / "reports" / "metrics_report.json")


if __name__ == "__main__":
    unittest.main()
