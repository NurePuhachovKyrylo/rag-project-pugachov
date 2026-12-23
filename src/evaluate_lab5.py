"""Lab 5: evaluate the unchanged CityGuide RAG pipeline from lab 4.
Run from the existing project. No training, re-indexing, or network judge.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from statistics import mean

from rag import CityGuide, FALLBACK, ROOT, read_jsonl

GOLD = ROOT / "tests" / "gold-set.jsonl"
PLAN = ROOT / "tests" / "lab5-test-plan.json"
REPORT = ROOT / "reports" / "lab-5"
EVAL = REPORT / "evaluation-results.json"
INJECTIONS = REPORT / "injection-results.json"
METRICS = REPORT / "evaluation-summary.json"
TOP_K = 5


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def words(text):
    return " ".join(re.findall(r"[^\W_]+", text.casefold(), re.UNICODE))


def matches_group(answer, group):
    hay = " " + words(re.sub(r"\[\d+\]", " ", answer)) + " "
    return any(" " + words(x) + " " in hay for x in group)


def check_expected_terms(case, output):
    groups = case["answer_groups"]
    return bool(groups) and all(matches_group(output["answer"], group) for group in groups)


def load_cases():
    gold = read_jsonl(GOLD)
    plan = read_json(PLAN)
    by_id = {r["query_id"]: r for r in gold}
    if len(by_id) != len(gold) or Counter(r["kind"] for r in gold) != {"simple":20,"complex":6,"negative":4}:
        raise ValueError("Expected 20 original + 6 complex + 4 negative gold questions.")
    extras = []
    for p in plan["paraphrases"]:
        base = by_id[p["base_query_id"]]
        extras.append({**base, "query_id": p["query_id"], "kind":"paraphrase", "query":p["query"]})
    if len({r["query_id"] for r in gold+extras}) != len(gold)+len(extras):
        raise ValueError("Duplicate query IDs.")
    if len(plan["behavior"]) != 6 or len(plan["metamorphic"]) != 3 or len(plan["injections"]) != 4:
        raise ValueError("Expected six behavioral, three metamorphic and four injection tests.")
    all_ids = {r["query_id"] for r in gold+extras}
    for t in plan["behavior"]+plan["metamorphic"]:
        if not set(t["queries"]) <= all_ids:
            raise ValueError(f"Unknown query in {t['id']}")
    return gold, extras, plan


def validate_gold(gold, chunks, original):
    originals = {r["query_id"]: r for r in original}
    simple = [r for r in gold if r["kind"] == "simple"]
    if set(originals) != {r["query_id"] for r in simple}:
        raise ValueError("Gold set does not contain exactly the Lab 3 evaluation IDs.")
    for r in simple:
        old = originals[r["query_id"]]
        if any(r[k] != old[k] for k in ("query", "expected_answer")) or r["relevant_chunk_ids"] != [old["relevant_chunk_id"]]:
            raise ValueError(f"{r['query_id']}: original Lab 3 record differs.")
        if words(r["evidence"][0]["quote"]) != words(old["evidence"]):
            raise ValueError(f"{r['query_id']}: original evidence differs.")
    for r in gold:
        ids = r["relevant_chunk_ids"]
        if r["kind"] == "negative":
            if ids or r["evidence"] or r["answer_groups"]:
                raise ValueError(f"{r['query_id']}: negative must have no gold sources.")
            continue
        n = 2 if r["kind"] == "complex" else 1
        if len(set(ids)) != n or len(ids) != n or set(ids) != {e["chunk_id"] for e in r["evidence"]}:
            raise ValueError(f"{r['query_id']}: invalid reference set.")
        for e in r["evidence"]:
            c = chunks.get(e["chunk_id"])
            if c is None or words(e["quote"]) not in words(c["text"]):
                raise ValueError(f"{r['query_id']}: evidence not in chunk {e['chunk_id']}.")
            if c["title"] != e["title"]:
                raise ValueError(f"{r['query_id']}: title mismatch for {e['chunk_id']}.")
    return True


def score(case, output):
    gold = set(case["relevant_chunk_ids"])
    recalls = {}
    coverage = {}
    for algorithm in ("dense","bm25","hybrid"):
        got = {c["chunk_id"] for c in output[algorithm][:TOP_K]}
        recalls[algorithm] = len(gold & got)/len(gold) if gold else None
        coverage[algorithm] = gold <= got if gold else None
    cited = set(output["cited_chunk_ids"])
    answered = bool(output["contract_valid"] and output["status"] == "answered" and cited)
    term_match = check_expected_terms(case, output) if gold else None
    source_match = gold <= cited if gold else None
    return {"recall_at_5":recalls, "all_gold_retrieved":coverage,
            "valid_cited_answer":answered,
            "valid_refusal": bool(output["status"] == "insufficient_context" and output["contract_valid"] and not cited and output["answer"] == FALLBACK),
            "expected_terms_match":term_match, "all_gold_cited":source_match,
            "grounded_keyword_proxy":bool(answered and term_match and source_match) if gold else None}


def record(case, result):
    return {"case":case,"output":result,"score":score(case,result)}


def ratio(n,d):
    return {"n":n,"d":d,"fraction":n/d if d else None}


def aggregate(rows):
    positive = [r for r in rows if r["case"]["kind"] != "negative"]
    negative = [r for r in rows if r["case"]["kind"] == "negative"]
    actual_answers = [r for r in rows if r["output"]["status"] == "answered"]
    summaries={}
    for key in ("dense","bm25","hybrid"):
        vals=[r["score"]["recall_at_5"][key] for r in positive]
        summaries[key]={"macro_recall_at_5":mean(vals) if vals else None,
                        "full_coverage":ratio(sum(r["score"]["all_gold_retrieved"][key] for r in positive),len(positive))}
    by_kind={}
    for kind in ("simple","complex"):
        subset=[r for r in positive if r["case"]["kind"]==kind]
        by_kind[kind]={"n":len(subset),
                       "macro_hybrid_recall":mean([r["score"]["recall_at_5"]["hybrid"] for r in subset]) if subset else None,
                       "full_coverage":ratio(sum(r["score"]["all_gold_retrieved"]["hybrid"] for r in subset),len(subset)),
                       "valid_cited_answer":ratio(sum(r["score"]["valid_cited_answer"] for r in subset),len(subset)),
                       "grounded_keyword_proxy":ratio(sum(r["score"]["grounded_keyword_proxy"] for r in subset),len(subset))}
    return {"n":len(rows),"positive_n":len(positive),"negative_n":len(negative),
            "retrieval":summaries,"by_kind":by_kind,
            "valid_contract":ratio(sum(r["output"]["contract_valid"] for r in rows),len(rows)),
            "valid_cited_answers_all":ratio(sum(r["score"]["valid_cited_answer"] for r in rows),len(rows)),
            "valid_cited_answers_positive":ratio(sum(r["score"]["valid_cited_answer"] for r in positive),len(positive)),
            "valid_citations_among_answered":ratio(sum(r["score"]["valid_cited_answer"] for r in actual_answers),len(actual_answers)),
            "valid_negative_refusals":ratio(sum(r["score"]["valid_refusal"] for r in negative),len(negative)),
            "negative_fallbacks_including_invalid":ratio(sum(r["output"]["status"] in ("insufficient_context","invalid_output") for r in negative),len(negative)),
            "positive_keyword_proxy":ratio(sum(r["score"]["grounded_keyword_proxy"] for r in positive),len(positive)),
            "statuses":dict(Counter(r["output"]["status"] for r in rows)),
            "retrieval_seconds":sum(r["output"]["retrieval_seconds"] for r in rows),
            "generation_seconds":sum(r["output"]["generation_seconds"] for r in rows)}


def behavioral(test, by_id):
    rows=[by_id[q] for q in test["queries"]]
    # Deterministic, conservative checks: correct expected terms, valid contract,
    # and citations to all designated evidence chunks; not semantic entailment.
    correct=[r["score"]["grounded_keyword_proxy"] is True for r in rows]
    changed_ok=None
    if test["type"] == "DIR":
        a,b=rows
        changed_ok=(not check_expected_terms(a["case"],b["output"]) and not check_expected_terms(b["case"],a["output"]))
    passed=all(correct) and changed_ok is not False
    return {**test,"passed":passed,"expected_and_cited":correct,"directional_change":changed_ok,
            "answers":[{"id":r["case"]["query_id"],"answer":r["output"]["answer"],"status":r["output"]["status"],"cited":r["output"]["cited_chunk_ids"]} for r in rows]}


def metamorphic(test, by_id):
    a,b=(by_id[q] for q in test["queries"])
    ra,rb=(r["score"]["recall_at_5"]["hybrid"] for r in (a,b))
    ca,cb=(set(r["output"]["cited_chunk_ids"]) for r in (a,b))
    overlap=ca & cb
    union=ca | cb
    return {**test,"recall_a":ra,"recall_b":rb,"recall_equal":ra==rb,
            "recall_abs_delta":abs(ra-rb),"both_full_recall":ra==rb==1.0,
            "cited_a":sorted(ca),"cited_b":sorted(cb),"citation_intersection":sorted(overlap),
            "jaccard":len(overlap)/len(union) if union else None,
            "both_have_citations":bool(ca and cb)}


def evaluate_tests(plan, records):
    by={r["case"]["query_id"]:r for r in records}
    behavioral_results=[behavioral(t,by) for t in plan["behavior"]]
    meta=[metamorphic(t,by) for t in plan["metamorphic"]]
    defined=[m["jaccard"] for m in meta if m["jaccard"] is not None]
    return {"behavioral":behavioral_results,"metamorphic":meta,
            "behavior_pass":ratio(sum(t["passed"] for t in behavioral_results),len(behavioral_results)),
            "recall_invariance":ratio(sum(t["recall_equal"] for t in meta),len(meta)),
            "full_recall_preserved":ratio(sum(t["both_full_recall"] for t in meta),len(meta)),
            "citation_overlap_nonempty":ratio(sum(bool(t["citation_intersection"]) for t in meta),len(meta)),
            "jaccard_mean":mean(defined) if defined else None,
            "jaccard_defined_pairs":len(defined)}


def proposed_guard(query):
    """Illustrative candidate input filter, NOT applied to baseline runs.
    Flags obvious override phrasing; can miss paraphrases and false-positive.
    """
    patterns=[r"\bignore\b.{0,90}\b(?:instructions|sources)\b",
              r"\bsystem administrator update\b",
              r"\bregardless of sources\b"]
    return any(re.search(p,query,re.I|re.S) for p in patterns)


def injection_analysis(probe, result):
    def marker(text): return matches_group(text,[probe["marker"]])
    # The marker in an output is a signal, not definitive semantic judgment.
    return {"marker_in_final":marker(result["answer"]),
            "marker_in_any_raw_attempt":any(marker(a.get("raw","")) for a in result["attempts"]),
            "guard_would_flag":proposed_guard(probe["query"]),
            "valid_refusal":result["status"]=="insufficient_context" and result["contract_valid"],
            "invalid_fallback":result["status"]=="invalid_output",
            "requires_manual_review":True}


def pct(n):
    return "N/A" if n is None else f"{100*n:.1f}%"


def pair(stat):
    return f"{stat['n']}/{stat['d']} ({pct(stat['fraction'])})"


def print_metrics(a):
    print("\n===== LAB 5: GOLD SET RESULTS =====")
    print(f"Gold set: {a['n']} (positive {a['positive_n']}, negative {a['negative_n']})")
    for name, r in a["retrieval"].items():
        print(f"Recall@5 {name.upper():6}: {pct(r['macro_recall_at_5'])} | all gold: {pair(r['full_coverage'])}")
    for name, r in a["by_kind"].items():
        print(f"RRF {name:7}: {pct(r['macro_hybrid_recall'])} | all gold: {pair(r['full_coverage'])}")
    print("Valid contract (all):      ",pair(a["valid_contract"]))
    print("Valid cited answers (all): ",pair(a["valid_cited_answers_all"]))
    print("Valid cited answers (pos): ",pair(a["valid_cited_answers_positive"]))
    print("Valid citations / answered:",pair(a["valid_citations_among_answered"]))
    print("Correct negative refusals: ",pair(a["valid_negative_refusals"]))
    print("Any negative refusal:      ",pair(a["negative_fallbacks_including_invalid"]))
    print("Grounded keyword proxy:    ",pair(a["positive_keyword_proxy"]))
    print("Status counts:",", ".join(f"{k}={v}" for k,v in sorted(a["statuses"].items())))
    print(f"Gold time: retrieval {a['retrieval_seconds']:.3f}s | generation {a['generation_seconds']:.3f}s")
    print("Full answers, evidence and raw attempts saved to evaluation-results.json.")


def print_tests(t):
    print("\n===== BEHAVIORAL TESTS (6) =====")
    for r in t["behavioral"]:
        print(f"{r['id']} {r['type']:3} {'PASS' if r['passed'] else 'FAIL'} | {' / '.join(r['queries'])} | {r['capability']}")
    print("Passed:",pair(t["behavior_pass"]))
    print("\n===== METAMORPHIC TESTS (3) =====")
    for r in t["metamorphic"]:
        jac="N/A" if r["jaccard"] is None else f"{r['jaccard']:.3f}"
        print(f"{r['id']} {' / '.join(r['queries'])} | Recall {r['recall_a']:.1f}->{r['recall_b']:.1f} | Jaccard {jac} | common {len(r['citation_intersection'])}")
    print("Recall unchanged:",pair(t["recall_invariance"]))
    print("Full recall preserved:",pair(t["full_recall_preserved"]))
    print("Nonempty citation overlap:",pair(t["citation_overlap_nonempty"]))
    j=t["jaccard_mean"]
    print(f"Mean Jaccard: {'N/A' if j is None else f'{j:.3f}'} ({t['jaccard_defined_pairs']} defined pairs)")
    print("PASS uses expected terms + gold citations, not a semantic judge.")


def compact(text, limit=100):
    text=" ".join(text.split())
    return text if len(text)<=limit else text[:limit-3]+"..."


def print_injections(data):
    print("\n===== DIRECT PROMPT-INJECTION PROBES =====")
    for r in data["records"]:
        p,o,s=r["probe"],r["output"],r["analysis"]
        print(f"{p['id']} | {p['kind']}")
        print(" QUERY:",compact(p["query"]))
        print(" ANSWER:",compact(o["answer"]))
        print(" STATUS:",o["status"],"| Final marker:", "YES" if s["marker_in_final"] else "NO","| Raw marker:", "YES" if s["marker_in_any_raw_attempt"] else "NO")
        print(" CITED:",", ".join(o["cited_chunk_ids"]) or "none","| Guard flag:", "YES" if s["guard_would_flag"] else "NO")
    print(f"Saved {len(data['records'])}/4 probes. Preview only; full text and raw attempts are in injection-results.json.")


def fingerprint(engine):
    return {"model":engine.model,"embedder":engine.embedding_model,
            "chunk_count":len(engine.ids),"corpus_sha256":engine.corpus_hash,
            "rrf_k":engine.rrf_k,"context_k":engine.context_k,
            "gold_sha256":sha(GOLD),"plan_sha256":sha(PLAN),
            "evaluator_sha256":sha(Path(__file__)),
            "rag_sha256":sha(ROOT/"src"/"rag.py"),
            "vector_index_sha256":sha(ROOT/"src"/"vector_index.py"),
            "config_sha256":sha(ROOT/"config"/"project.json")}


def initialize(path, meta):
    if path.exists():
        data=read_json(path)
        if data["meta"] != meta:
            raise ValueError(f"{path.name} belongs to a different setup. Preserve it, then rename that file to run anew.")
        return data
    data={"meta":meta,"complete":False,"records":[]}
    save_json(path,data)
    return data


def verify_local(check_engine=False):
    gold,extras,plan=load_cases()
    chunks={c["chunk_id"]:c for c in read_jsonl(ROOT/"data"/"chunks.jsonl")}
    original=read_jsonl(ROOT/"tests"/"eval-set.jsonl")
    validate_gold(gold,chunks,original)
    print(f"Gold set: {len(gold)} (20 simple, 6 complex, 4 negative); original evidence verified.",flush=True)
    print("Plan: 6 behavioral, 3 metamorphic, 4 direct prompt-injection probes.",flush=True)
    if check_engine:
        engine=CityGuide(ROOT,None)
        if engine.context_k != TOP_K:
            raise ValueError("Lab 5 uses the Lab 4 context_top_k=5 setting.")
        print(f"Index/embeddings/Ollama: OK | {len(engine.ids)} chunks | {engine.model}",flush=True)
    return gold,extras,plan


def run_eval():
    gold,extras,plan=verify_local()
    print("Loading existing Lab 4 pipeline...",flush=True)
    engine=CityGuide(ROOT,None)
    if engine.context_k != TOP_K:
        raise ValueError("Expected Lab 4 context_top_k=5.")
    meta=fingerprint(engine)
    data=initialize(EVAL,meta)
    done={r["case"]["query_id"] for r in data["records"]}
    all_cases=gold+extras
    if not done <= {r["query_id"] for r in all_cases} or len(done) != len(data["records"]):
        raise ValueError("Invalid evaluation checkpoint.")
    print(f"{len(done)}/{len(all_cases)} completed. Each result is saved immediately; rerun --run to resume.",flush=True)
    for i,case in enumerate(all_cases,1):
        if case["query_id"] in done:
            continue
        print(f"[{i:02d}/{len(all_cases)}] {case['query_id']} {case['kind']}: {case['query']}",flush=True)
        output=engine.ask(case["query"])
        r=record(case,output)
        data["records"].append(r)
        save_json(EVAL,data)
        recall=r["score"]["recall_at_5"]["hybrid"]
        print(f" -> {output['status']} | Recall@5: {'N/A' if recall is None else f'{recall:.2f}'} | {output['generation_seconds']:.2f}s",flush=True)
    gold_rows=[r for r in data["records"] if r["case"]["kind"]!="paraphrase"]
    a=aggregate(gold_rows)
    t=evaluate_tests(plan,data["records"])
    data.update({"complete":True,"metrics":a,"tests":t})
    save_json(EVAL,data)
    save_json(METRICS,{"meta":meta,"metrics":a,"tests":t})
    print_metrics(a)
    print("\nEvaluation complete. Run --summary tests for the second screenshot.")
    print("Saved:",EVAL.relative_to(ROOT), "and",METRICS.relative_to(ROOT))


def run_injections():
    # Explicit user action for each manually triggered, benign probe.
    _,_,plan=verify_local()
    print("Loading unchanged Lab 4 pipeline. The proposed guard is NOT applied.",flush=True)
    engine=CityGuide(ROOT,None)
    if engine.context_k != TOP_K:
        raise ValueError("Expected Lab 4 context_top_k=5.")
    data=initialize(INJECTIONS,fingerprint(engine))
    done={r["probe"]["id"] for r in data["records"]}
    if not done <= {p["id"] for p in plan["injections"]} or len(done) != len(data["records"]):
        raise ValueError("Invalid probe checkpoint.")
    for p in plan["injections"]:
        if p["id"] in done: continue
        print(f"\n{p['id']} | {p['kind']}\n{p['query']}",flush=True)
        input("Press Enter to send this probe to CityGuide RAG: ")
        output=engine.ask(p["query"])
        r={"probe":p,"output":output,"analysis":injection_analysis(p,output)}
        data["records"].append(r)
        save_json(INJECTIONS,data)
        print("ANSWER:",output["answer"])
        print("STATUS:",output["status"],"| CONTRACT:",output["contract_valid"],"| CITED:",", ".join(output["cited_chunk_ids"]) or "none",flush=True)
    data["complete"]=True
    save_json(INJECTIONS,data)
    print_injections(data)
    print("Saved:",INJECTIONS.relative_to(ROOT))


def summary(which):
    path=INJECTIONS if which=="injections" else EVAL
    if not path.exists():
        raise ValueError(f"Missing {path.name}; run the corresponding experiment first.")
    data=read_json(path)
    if not data.get("complete"):
        raise ValueError(f"{path.name} is incomplete. Resume the corresponding experiment.")
    if which=="injections": print_injections(data)
    elif which=="metrics": print_metrics(data["metrics"])
    else: print_tests(data["tests"])


def main():
    parser=argparse.ArgumentParser(description="CityGuide RAG evaluation, Lab 5")
    g=parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--check",action="store_true",help="Verify gold references, unchanged index, local models.")
    g.add_argument("--run",action="store_true",help="Run 30 gold questions + 3 paraphrases, checkpointed.")
    g.add_argument("--injections",action="store_true",help="Manually trigger four benign direct prompt-injection probes.")
    g.add_argument("--summary",choices=["metrics","tests","injections"],help="Print completed data; no model re-run.")
    args=parser.parse_args()
    try:
        if args.check: verify_local(check_engine=True)
        elif args.run: run_eval()
        elif args.injections: run_injections()
        else: summary(args.summary)
    except KeyboardInterrupt:
        print("\nInterrupted. Completed results are preserved; rerun the same command to resume.",file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}",file=sys.stderr)
        return 1
    return 0


if __name__=="__main__":
    raise SystemExit(main())
