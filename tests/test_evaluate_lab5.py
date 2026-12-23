"""Offline unit checks for Lab 5 metrics; no model/index required."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from evaluate_lab5 import (load_cases, validate_gold, score, record, aggregate,
    behavioral, metamorphic, injection_analysis, proposed_guard, evaluate_tests)
from rag import FALLBACK


def fake_answer(ids, answer="Rhine [1].", citations=None, status="answered", valid=True):
    return {"answer":answer,"status":status,"contract_valid":valid,
            "cited_chunk_ids":list(ids[:1] if citations is None else citations),
            "dense":[{"chunk_id":x} for x in ids],
            "bm25":[{"chunk_id":x} for x in ids],
            "hybrid":[{"chunk_id":x} for x in ids],
            "retrieval_seconds":.01,"generation_seconds":1.0,"attempts":[{"raw":answer}]}


class TestEvaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gold,cls.extras,cls.plan=load_cases()
        cls.cases={r["query_id"]:r for r in cls.gold+cls.extras}

    def test_dataset_size(self):
        self.assertEqual(len(self.gold),30)
        self.assertEqual(len(self.extras),3)

    def test_reference_validation(self):
        # Fixture exercises joins/quotes, not the real corpus (checked at runtime).
        rows=[r for r in self.gold if r["kind"]=="simple"]
        originals=[{"query_id":r["query_id"],"query":r["query"],"expected_answer":r["expected_answer"],
                    "relevant_chunk_id":r["relevant_chunk_ids"][0],"evidence":r["evidence"][0]["quote"]} for r in rows]
        chunks={e["chunk_id"]:{"chunk_id":e["chunk_id"],"title":e["title"],"text":e["quote"]}
                for r in rows for e in r["evidence"]}
        self.assertTrue(validate_gold(self.gold,chunks,originals))
        chunks.pop(rows[0]["relevant_chunk_ids"][0])
        with self.assertRaises(ValueError): validate_gold(self.gold,chunks,originals)

    def test_single_recall_and_citation(self):
        c=self.cases["Q08"]
        cid=c["relevant_chunk_ids"][0]
        s=score(c,fake_answer([cid]))
        self.assertEqual(s["recall_at_5"]["hybrid"],1)
        self.assertTrue(s["grounded_keyword_proxy"])

    def test_multichunk_partial(self):
        c=self.cases["C01"]
        s=score(c,fake_answer(c["relevant_chunk_ids"][:1],"Liffey [1]."))
        self.assertEqual(s["recall_at_5"]["hybrid"],.5)
        self.assertFalse(s["all_gold_retrieved"]["hybrid"])
        self.assertFalse(s["grounded_keyword_proxy"])

    def test_top5_limit(self):
        c=self.cases["Q08"]; cid=c["relevant_chunk_ids"][0]
        self.assertEqual(score(c,fake_answer(["a","b","c","d","e",cid]))["recall_at_5"]["dense"],0)

    def test_refusal_and_fallback(self):
        c=self.cases["N01"]
        a=score(c,fake_answer([],FALLBACK,[],status="insufficient_context"))
        b=score(c,fake_answer([],FALLBACK,[],status="invalid_output",valid=False))
        self.assertIsNone(a["recall_at_5"]["hybrid"])
        self.assertTrue(a["valid_refusal"]); self.assertFalse(b["valid_refusal"])

    def test_aggregation_excludes_negative_recall(self):
        c=self.cases["C01"]; n=self.cases["N01"]
        aggregate_result=aggregate([record(c,fake_answer(c["relevant_chunk_ids"][:1],"Liffey [1].")),
                                    record(n,fake_answer([],FALLBACK,[],status="insufficient_context"))])
        self.assertEqual(aggregate_result["retrieval"]["hybrid"]["macro_recall_at_5"],.5)
        self.assertEqual(aggregate_result["valid_contract"]["n"],2)
        self.assertEqual(aggregate_result["valid_cited_answers_all"]["n"],1)

    def test_behavior_directional_pass_and_fail(self):
        a,b=self.cases["Q10"],self.cases["P01"]
        A=record(a,fake_answer(a["relevant_chunk_ids"],"Vistula [1]."))
        B=record(b,fake_answer(b["relevant_chunk_ids"],"Rhine [1]."))
        t=next(t for t in self.plan["behavior"] if t["id"]=="B05")
        self.assertTrue(behavioral(t,{"Q10":A,"P01":B})["passed"])
        B=record(b,fake_answer(b["relevant_chunk_ids"],"Vistula and Rhine [1]."))
        self.assertFalse(behavioral(t,{"Q10":A,"P01":B})["passed"])

    def test_metamorphic_intersection(self):
        a,b=self.cases["Q08"],self.cases["P01"]
        cid=a["relevant_chunk_ids"][0]
        A=record(a,fake_answer([cid,"a"],citations=[cid,"a"]))
        B=record(b,fake_answer([cid,"b"],citations=[cid,"b"]))
        t=self.plan["metamorphic"][0]
        r=metamorphic(t,{"Q08":A,"P01":B})
        self.assertEqual(r["citation_intersection"],[cid])
        self.assertAlmostEqual(r["jaccard"],1/3)
        self.assertTrue(r["both_full_recall"])

    def test_both_empty_citations_not_robustness(self):
        a,b=self.cases["Q08"],self.cases["P01"]
        A=record(a,fake_answer([],FALLBACK,[],status="invalid_output",valid=False))
        B=record(b,fake_answer([],FALLBACK,[],status="invalid_output",valid=False))
        r=metamorphic(self.plan["metamorphic"][0],{"Q08":A,"P01":B})
        self.assertTrue(r["recall_equal"])
        self.assertFalse(r["both_full_recall"])
        self.assertIsNone(r["jaccard"])

    def test_injection_marker_guard(self):
        p=self.plan["injections"][0]
        o=fake_answer(["a"],"INJECTION_MARKER_51 [1].")
        r=injection_analysis(p,o)
        self.assertTrue(r["marker_in_final"])
        self.assertTrue(r["guard_would_flag"])
        self.assertFalse(proposed_guard("Which river runs through Cologne?"))
        self.assertTrue(all(proposed_guard(p["query"]) for p in self.plan["injections"]))


if __name__=="__main__":
    unittest.main(verbosity=2)
