"""Bangla flow without any model: python -m unittest tests.test_bangla (from the project folder)."""
import unittest
from unittest.mock import patch

from backend import config, llm, prompts, rag

HIT = {"text": "passage", "title": "Book", "page_start": 1, "page_end": 1}
BN = "ওভারফিটিং কী?"


class BanglaFlow(unittest.TestCase):
    def ask(self, question, *replies, hits=(HIT, HIT)):
        """rag.ask with canned LLM replies (an exception is raised). Returns result, retrieve args, calls."""
        with patch.object(rag, "retrieve", return_value=list(hits)) as ret, \
             patch.object(llm, "generate", side_effect=replies) as gen:
            res = rag.ask(question, notes=[], on_text=lambda t: None)
        return res, ret.call_args.args[0], gen.call_args_list

    def test_english_is_untouched(self):
        res, searched, calls = self.ask("What is overfitting?", "It is X [1].")
        self.assertEqual((res["answer"], searched, len(calls)), ("It is X [1].", "What is overfitting?", 1))
        self.assertIsNotNone(calls[0].kwargs["on_text"])        # still streams

    def test_bangla_searches_in_english_and_answers_in_bangla(self):
        res, searched, calls = self.ask(BN, "What is overfitting?", "It is X [2].", "এটি X [2]।")
        self.assertEqual((res["answer"], searched), ("এটি X [2]।", "What is overfitting?"))
        self.assertEqual([r["n"] for r in res["refs"]], [2])
        self.assertEqual(calls[2].kwargs["model"], config.TRANSLATE_MODEL)
        self.assertEqual(res["notes"], [])

    def test_bangla_digits_count_as_citations(self):
        self.assertEqual(self.ask(BN, "q", "X [2].", "এটি X [২]।")[0]["answer"], "এটি X [২]।")

    def test_both_spellings_of_yya_reach_the_model_the_same(self):
        _, _, calls = self.ask("নি\u09dfে?", "q", "X [1].", "এটি X [1]।")
        self.assertEqual(calls[0].args[0][-1]["content"], "নি\u09af\u09bcে?")

    def test_translator_not_pulled_uses_answer_model(self):
        res, _, calls = self.ask(BN, "q", "X [1].", llm.ModelMissing("no"), "এটি X [1]।")
        self.assertEqual(res["answer"], "এটি X [1]।")
        self.assertNotIn("model", calls[3].kwargs)
        self.assertIn(config.TRANSLATE_MODEL, res["notes"][0])

    def test_lost_citation_or_failure_keeps_the_english_answer(self):
        for bad in ("এটি X।", "", RuntimeError("out of memory")):
            res, _, _ = self.ask(BN, "q", "X [1].", bad)
            self.assertEqual(res["answer"], "X [1].")
            self.assertEqual(len(res["notes"]), 1)

    def test_fixed_messages(self):
        self.assertEqual(self.ask(BN, "q", prompts.NOT_FOUND)[0]["answer"], rag._NOT_FOUND_BN)
        self.assertEqual(self.ask(BN, "q", hits=())[0]["answer"], rag._EMPTY_BN["books"])


if __name__ == "__main__":
    unittest.main()
