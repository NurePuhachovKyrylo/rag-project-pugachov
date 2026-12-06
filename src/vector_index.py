"""CityGuide RAG, lab 3: local embeddings, persistent Chroma and retrieval evaluation."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / 'data' / 'chunks.jsonl'
CONFIG = ROOT / 'config' / 'project.json'
EVAL_SET = ROOT / 'tests' / 'eval-set.jsonl'
INDEX = ROOT / 'data' / 'chroma'
REPORT = ROOT / 'reports' / 'lab-3'
COLLECTION = 'cityguide'
EF_VALUES = (20, 50, 100)
DEMO_IDS = ('Q01', 'Q03', 'Q08', 'Q15', 'Q17')


def read_jsonl(path):
    with path.open(encoding='utf-8-sig') as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_inputs():
    config = json.loads(CONFIG.read_text(encoding='utf-8-sig'))
    chunks = read_jsonl(CORPUS)
    cases = read_jsonl(EVAL_SET)
    by_id = {c['chunk_id']: c for c in chunks}
    if not chunks or len(by_id) != len(chunks):
        raise ValueError('Corpus is empty or contains duplicate chunk IDs.')
    if not 15 <= len(cases) <= 25:
        raise ValueError('Expected 15–25 evaluation queries.')
    if len({c['query_id'] for c in cases}) != len(cases):
        raise ValueError('Duplicate evaluation query IDs.')
    for case in cases:
        chunk = by_id.get(case['relevant_chunk_id'])
        if chunk is None or case['evidence'] not in chunk['text']:
            raise ValueError(f"Missing source evidence for {case['query_id']}; use the original lab 2 corpus.")
    return config, chunks, cases


def load_model(model_name):
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    # CPU-only inference: no GPU toolkit or training needed.
    return SentenceTransformer(model_name, device='cpu')


def encode(model, texts, show_progress=False):
    return model.encode(texts, batch_size=32, normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=show_progress)


def open_client():
    import chromadb
    from chromadb.config import Settings
    INDEX.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(INDEX), settings=Settings(anonymized_telemetry=False))


def get_collection(client):
    return client.get_collection(COLLECTION, embedding_function=None)


def dense_search(collection, model, query, top_k=5):
    """Shared retrieval function for subsequent labs. Higher score = more similar."""
    if not query.strip():
        raise ValueError('Query must not be empty.')
    vector = encode(model, [query])
    return query_vectors(collection, vector, top_k)[0]


def query_vectors(collection, vectors, top_k=5):
    if top_k < 1 or collection.count() == 0:
        raise ValueError('Positive top_k and nonempty index required.')
    result = collection.query(query_embeddings=vectors.tolist(),
                              n_results=min(top_k, collection.count()),
                              include=['documents', 'metadatas', 'distances'])
    output = []
    for ids, docs, metadata, distances in zip(result['ids'], result['documents'],
                                              result['metadatas'], result['distances']):
        output.append([{'rank': rank, 'chunk_id': cid, 'score': 1.0 - float(distance),
                        'distance': float(distance), 'text': doc, **meta}
                       for rank, (cid, doc, meta, distance) in
                       enumerate(zip(ids, docs, metadata, distances), 1)])
    return output


def evaluate(collection, vectors, cases):
    start = perf_counter()
    retrieved = query_vectors(collection, vectors, 10)
    query_seconds = perf_counter() - start
    details = []
    for case, hits in zip(cases, retrieved):
        rank = next((h['rank'] for h in hits if h['chunk_id'] == case['relevant_chunk_id']), None)
        details.append({'query_id': case['query_id'], 'query': case['query'],
                        'expected_chunk_id': case['relevant_chunk_id'], 'rank': rank,
                        'hit_at_5': rank is not None and rank <= 5,
                        'hit_at_10': rank is not None and rank <= 10,
                        'top10': [{k: h[k] for k in ('rank','chunk_id','title','score')} for h in hits]})
    n = len(cases)
    hits5 = sum(d['hit_at_5'] for d in details)
    hits10 = sum(d['hit_at_10'] for d in details)
    return {'queries': n, 'hits_at_5': hits5, 'hits_at_10': hits10,
            'recall_at_5': hits5/n, 'recall_at_10': hits10/n,
            'query_seconds_total': query_seconds, 'details': details}


def choose_trial(trials):
    # Maximize Recall@5, then Recall@10; if tied use the smaller search budget.
    return max(trials, key=lambda r: (r['recall_at_5'], r['recall_at_10'], -r['ef_search']))


def index_size_bytes():
    return sum(p.stat().st_size for p in INDEX.rglob('*') if p.is_file())


def build():
    config, chunks, cases = load_inputs()
    REPORT.mkdir(parents=True, exist_ok=True)
    for name in ('stats.json', 'eval-details.json', 'search-examples.json'):
        (REPORT / name).unlink(missing_ok=True)
    model_name = config['embedding_model']
    print(f'Validated {len(chunks)} chunks and {len(cases)} evaluation queries.', flush=True)
    print(f'Loading {model_name} on CPU (first run downloads model)...', flush=True)
    model = load_model(model_name)
    # Preserve lab 2 chunk boundaries. Default MiniLM length limit may truncate long chunks.
    seq_limit = model.max_seq_length
    # Tokenizer count, including special tokens, before model truncation.
    truncated = sum(len(model.tokenizer(c['text'], truncation=False, verbose=False)['input_ids']) > seq_limit
                    for c in chunks)
    start = perf_counter()
    print('Encoding corpus...', flush=True)
    vectors = encode(model, [c['text'] for c in chunks], show_progress=True)
    embed_seconds = perf_counter() - start
    if len(vectors) != len(chunks):
        raise RuntimeError('Embedding count mismatch.')
    dimension = int(vectors.shape[1])
    query_vectors_array = encode(model, [c['query'] for c in cases])
    client = open_client()
    # Rebuild only our named collection, never delete the source corpus.
    if COLLECTION in [getattr(c, 'name', c) for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    start = perf_counter()
    collection = client.create_collection(COLLECTION, embedding_function=None,
        configuration={'hnsw': {'space': 'cosine', 'ef_construction': 100,
            'ef_search': EF_VALUES[0], 'max_neighbors': 16, 'num_threads': 4,
            'batch_size': 100, 'sync_threshold': 100}})
    for i in range(0, len(chunks), 100):
        batch = chunks[i:i+100]
        # All metadata from the ingestion step is scalar and retained in Chroma.
        collection.add(ids=[c['chunk_id'] for c in batch],
            embeddings=vectors[i:i+len(batch)].tolist(), documents=[c['text'] for c in batch],
            metadatas=[{k:v for k,v in c.items() if k not in ('chunk_id','text')} for c in batch])
    index_seconds = perf_counter() - start
    if collection.count() != len(chunks):
        raise RuntimeError('Stored vector count mismatch.')
    print('Evaluating HNSW search parameters...', flush=True)
    trials = []
    for ef in EF_VALUES:
        collection.modify(configuration={'hnsw': {'ef_search': ef}})
        trials.append({'ef_search': ef, **evaluate(collection, query_vectors_array, cases)})
    best = choose_trial(trials)
    collection.modify(configuration={'hnsw': {'ef_search': best['ef_search']}})
    # Confirm the chosen configuration with a separate retrieval pass.
    final = evaluate(collection, query_vectors_array, cases)
    demos = [c for c in cases if c['query_id'] in DEMO_IDS]
    example_hits = query_vectors(collection, encode(model, [c['query'] for c in demos]), 5)
    examples = [{**case, 'results': hits} for case,hits in zip(demos, example_hits)]
    versions = {p: importlib.metadata.version(p) for p in ('chromadb','sentence-transformers','torch','transformers')}
    stats = {'corpus_sha256': fingerprint(CORPUS), 'eval_set_sha256': fingerprint(EVAL_SET),
        'documents': len({c['doc_id'] for c in chunks}), 'vectors': collection.count(),
        'dimension': dimension, 'embedding_model': model_name, 'embedding_device': 'cpu',
        'model_max_seq_length': seq_limit, 'chunks_exceeding_model_limit': truncated,
        'distance_metric': 'cosine', 'collection': COLLECTION,
        'index_path': str(INDEX.relative_to(ROOT)), 'index_size_bytes': index_size_bytes(),
        'embedding_seconds': embed_seconds, 'index_build_seconds': index_seconds,
        'python': platform.python_version(), 'package_versions': versions,
        'ef_search_selected': best['ef_search'],
        'trials': [{k:v for k,v in t.items() if k != 'details'} for t in trials],
        'final': {k:v for k,v in final.items() if k != 'details'}}
    write_json(REPORT / 'eval-details.json', {'trials': trials, 'final': final})
    write_json(REPORT / 'search-examples.json', examples)
    write_json(REPORT / 'stats.json', stats)
    print('\n=== LAB 3 RESULTS ===')
    print(f"Documents: {stats['documents']} | Vectors: {stats['vectors']}")
    print(f"Dimension: {dimension} | Index size: {stats['index_size_bytes']/1048576:.2f} MiB")
    print(f"Embedding: {embed_seconds:.2f} s | Index build: {index_seconds:.2f} s")
    print(f"Model token limit: {seq_limit} | Chunks exceeding limit: {truncated}")
    print('HNSW ef_search   Recall@5          Recall@10')
    for t in trials:
        print(f"{t['ef_search']:14d}   {t['hits_at_5']:2d}/{len(cases)} ({t['recall_at_5']:.1%})     {t['hits_at_10']:2d}/{len(cases)} ({t['recall_at_10']:.1%})")
    print(f"Selected ef_search: {best['ef_search']}")
    print(f"Final Recall@5: {final['recall_at_5']:.1%} | Recall@10: {final['recall_at_10']:.1%}")
    print('Five top-5 search examples saved to reports/lab-3/search-examples.json')
    print('Index: data/chroma | Results: reports/lab-3')
    print('LAB 3 COMPLETE', flush=True)


def search(query, top_k):
    config = json.loads(CONFIG.read_text(encoding='utf-8-sig'))
    stats = json.loads((REPORT / 'stats.json').read_text(encoding='utf-8'))
    if stats['corpus_sha256'] != fingerprint(CORPUS):
        raise ValueError('Corpus changed; rebuild the index first.')
    client = open_client()
    collection = get_collection(client)
    if collection.count() != stats['vectors']:
        raise ValueError('Index count changed; rebuild the index first.')
    model = load_model(config['embedding_model'])
    hits = dense_search(collection, model, query, top_k)
    print(f'\n=== TOP-{len(hits)} SEMANTIC SEARCH ===\nQuery: {query}')
    for h in hits:
        preview = h['text'][:180] + ('...' if len(h['text']) > 180 else '')
        print(f"\n{h['rank']}. {h['title']} | {h['chunk_id']} | similarity={h['score']:.4f}\n{preview}")
    write_json(REPORT / 'last-search.json', {'query': query, 'results': hits})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    sub.add_parser('check', help='Check source corpus and evaluation evidence; no ML dependencies.')
    sub.add_parser('build', help='Embed, build persistent index, evaluate and tune retrieval.')
    q = sub.add_parser('search', help='Search the persisted index from the command line.')
    q.add_argument('query')
    q.add_argument('--top-k', type=int, default=5)
    args = p.parse_args()
    if args.command == 'check':
        _, chunks, cases = load_inputs()
        print(f'Input check passed: {len(chunks)} chunks, {len(cases)} verified query/evidence pairs.')
    elif args.command == 'build':
        build()
    else:
        search(args.query, args.top_k)


if __name__ == '__main__':
    main()
