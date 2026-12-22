"""Dependency-free unit tests (no download, no Ollama, no Chroma changes)."""
import json
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rag import FALLBACK, generate_answer, rrf, validate_output, tokenize

SOURCES = [
    {"chunk_id":"a", "title":"Cologne", "text":"Cologne is on the Rhine."},
    {"chunk_id":"b", "title":"Dublin", "text":"Dublin is on the Liffey."},
]
def output(answer, citations, insufficient=False):
    return json.dumps({"answer":answer, "citations":citations, "insufficient_context":insufficient})

class TestRag(unittest.TestCase):
    def test_valid(self):
        result = validate_output(output("Rhine [1].", [1]), SOURCES)
        self.assertEqual(result["cited_chunk_ids"], ["a"])
        self.assertTrue(result["contract_valid"])

    def test_nonretrieved(self):
        with self.assertRaises(ValueError):
            validate_output(output("Rhine [3].", [3]), SOURCES)

    def test_mismatch(self):
        with self.assertRaises(ValueError):
            validate_output(output("Rhine [1].", [2]), SOURCES)

    def test_no_citation(self):
        with self.assertRaises(ValueError):
            validate_output(output("Rhine.", []), SOURCES)

    def test_refusal(self):
        result = validate_output(output(FALLBACK, [], True), SOURCES)
        self.assertEqual(result["status"], "insufficient_context")

    def test_retry(self):
        responses = iter([output("Rhine [8].", [8]), output("Rhine [1].", [1])])
        result = generate_answer("Which river?", SOURCES, lambda *_: next(responses))
        self.assertEqual(len(result["attempts"]), 2)
        self.assertTrue(result["contract_valid"])

    def test_retry_fallback(self):
        result = generate_answer("Which river?", SOURCES, lambda *_: "not JSON")
        self.assertEqual(result["status"], "invalid_output")
        self.assertEqual(result["answer"], FALLBACK)
        self.assertFalse(result["contract_valid"])

    def test_rrf(self):
        a, b = SOURCES
        result = rrf([[a, b], [b]], top_k=2)
        self.assertEqual(result[0]["chunk_id"], "b")
        self.assertAlmostEqual(result[0]["score"], 1/62 + 1/61)

    def test_tokenize(self):
        self.assertEqual(tokenize("Rhine, RIVER!"), ["rhine", "river"])

if __name__ == "__main__":
    unittest.main()
