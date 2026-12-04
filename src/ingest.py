"""Lab 2: reproducible thematic Wikipedia selection, cleaning, chunking and statistics."""
import argparse
from collections import Counter
from html.parser import HTMLParser
import json
from pathlib import Path
import random
import re
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
SOURCE = 'https://huggingface.co/datasets/wikimedia/wikipedia'
LICENSE = 'CC BY-SA 3.0 / GFDL (dataset card); Wikimedia text reuse terms apply'
SEED = 42

class TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.skip = 0
    def handle_starttag(self, tag, attrs):
        if tag in {'script', 'style'}:
            self.skip += 1
        elif tag in {'p','div','br','li','h1','h2','h3','h4','tr'}:
            self.parts.append(' ')
    def handle_endtag(self, tag):
        if tag in {'script','style'} and self.skip:
            self.skip -= 1
        elif tag in {'p','div','li','h1','h2','h3','h4','tr'}:
            self.parts.append(' ')
    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def clean_text(text):
    # HF already provides extracted Unicode text; ensure UTF-8 and normalize.
    text = str(text or '').encode('utf-8', errors='replace').decode('utf-8')
    text = unicodedata.normalize('NFC', text)
    if re.search(r'</?[A-Za-z][^>]*>', text):
        parser = TextExtractor()
        parser.feed(text)
        parser.close()
        text = ''.join(parser.parts)
    return ' '.join(text.split())

# A lead-based heuristic, not a Wikipedia category or a complete city list.
# Require a definitional construction near the start of the article.
PLACE = re.compile(r"\b(?:is|was)\s+(?:(?:a|an|the)\s+)?(?:[\w'-]+\s+){0,5}(?:city|town|municipality|urban settlement|capital city|capital)\b(?:\s+(?:of|in|on|near|at|and|with|located|which|that)\b|\s*[,.;:])", re.I)
BAD_TITLE = re.compile(r'^(?:list of|lists of|category:|template:|history of|geography of|timeline of)\b|\(disambiguation\)$', re.I)

def is_city(title, text):
    if BAD_TITLE.search(title) or title.casefold() in {'city','town','municipality','capital city','capital','urban settlement'}:
        return False
    lead = text[:450]
    # Avoid a match in an unrelated later sentence; allow abbreviation in names.
    match = PLACE.search(lead)
    return bool(match and match.start() < 140 and match.end() < 240)


def chunk_document(doc, size, overlap):
    words = doc['text'].split()
    start = 0
    i = 0
    while start < len(words):
        end = min(start + size, len(words))
        yield {'chunk_id': f"{doc['doc_id']}-{i:04d}", 'doc_id': doc['doc_id'],
               'chunk_index': i, 'title': doc['title'], 'url': doc['url'],
               'text': ' '.join(words[start:end]), 'start_word': start,
               'end_word': end, 'word_count': end-start, 'license': LICENSE}
        if end == len(words):
            break
        start = end - overlap
        i += 1


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='\n') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')


def read_jsonl(path):
    with path.open(encoding='utf-8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def select(rows, target, min_chars, progress=False):
    raw, cleaned, seen = [], [], set()
    scanned = 0
    for row in rows:
        scanned += 1
        title = str(row['title'])
        source_id = str(row['id'])
        if source_id in seen:
            continue
        text = clean_text(row['text'])
        if not is_city(title, text):
            continue
        seen.add(source_id)
        record = {'doc_id': 'simple-' + source_id, 'source_id': source_id,
                  'title': title, 'url': row['url'], 'text': row['text'], 'license': LICENSE}
        raw.append(record)
        if len(text) >= min_chars:
            cleaned.append({**record, 'text': text})
            if progress and len(cleaned) % 100 == 0:
                print(f"Selected {len(cleaned)}/{target}; scanned {scanned} articles", flush=True)
        if len(cleaned) == target:
            break
    if len(cleaned) != target:
        raise RuntimeError(f'Only {len(cleaned)} eligible documents found (target {target}); no final corpus written.')
    return raw, cleaned, scanned


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--revision', help='Optional HF dataset commit SHA for reproducibility')
    args = parser.parse_args()
    cfg = json.loads((ROOT/'config/project.json').read_text(encoding='utf-8'))
    d, c = cfg['dataset'], cfg['chunking']
    target, size, overlap, min_chars = (int(d['target_documents']), int(c['size_words']), int(c['overlap_words']), int(c['min_document_chars']))
    if not (500 <= target <= 10000 and 200 <= size <= 500 and .1 <= overlap/size <= .2):
        raise ValueError('Configuration does not satisfy laboratory requirements')
    from datasets import load_dataset
    from huggingface_hub import HfApi
    from importlib.metadata import version
    revision = HfApi().dataset_info(d['repository'], revision=args.revision).sha
    print(f"Dataset: {d['repository']} / {d['configuration']} / {d['split']}", flush=True)
    print(f"Revision: {revision}\nDownloading / scanning dataset (streaming)...", flush=True)
    rows = load_dataset(d['repository'], d['configuration'], split=d['split'], streaming=True, revision=revision)
    raw, cleaned, scanned = select(rows, target, min_chars, progress=True)
    chunks = [chunk for doc in cleaned for chunk in chunk_document(doc,size,overlap)]
    assert len({x['chunk_id'] for x in chunks}) == len(chunks)
    assert all(0 < x['word_count'] <= size for x in chunks)
    words = Counter(w for doc in cleaned for w in re.findall(r"[A-Za-z]+(?:['’-][A-Za-z]+)*", doc['text'].lower()))
    top = words.most_common(20)
    sample = random.Random(SEED).sample(cleaned, 10)
    data, reports = ROOT/'data', ROOT/'reports/lab-2'
    reports.mkdir(parents=True, exist_ok=True)
    write_jsonl(data/'raw.jsonl', raw)
    write_jsonl(data/'cleaned.jsonl', cleaned)
    write_jsonl(data/'chunks.jsonl', chunks)
    stats = {'repository': d['repository'], 'configuration': d['configuration'], 'split': d['split'], 'revision': revision,
             'source_url': SOURCE, 'license': LICENSE, 'scanned_articles': scanned,
             'documents_before_cleaning': len(raw), 'documents_after_cleaning': len(cleaned),
             'removed_short_documents': len(raw)-len(cleaned), 'chunk_count': len(chunks),
             'average_chunk_words': round(sum(x['word_count'] for x in chunks)/len(chunks), 2),
             'min_chunk_words': min(x['word_count'] for x in chunks), 'max_chunk_words': max(x['word_count'] for x in chunks),
             'chunk_size_words': size, 'overlap_words': overlap, 'min_document_chars': min_chars,
             'top_20_words': [{'word': w,'count': n} for w,n in top], 'sample_seed': SEED,
             'sample_doc_ids': [x['doc_id'] for x in sample], 'datasets_version': version('datasets'),
             'file_sizes_bytes': {p.name: p.stat().st_size for p in (data/'raw.jsonl',data/'cleaned.jsonl',data/'chunks.jsonl')}}
    (reports/'stats.json').write_text(json.dumps(stats, ensure_ascii=False, indent=2)+'\n',encoding='utf-8')
    review = ['# Ручна перевірка 10 випадкових документів','', 'Вибірка: random.Random(42).sample; перевірте повний очищений текст. Для кожного запишіть: тематична відповідність, залишки розмітки, читабельність; якщо є недоліки — опишіть.','']
    for i,doc in enumerate(sample,1):
        review += [f"## {i}. {doc['title']} ({doc['doc_id']})",f"Джерело: {doc['url']}",f"Довжина: {len(doc['text'])} символів.",'',doc['text'],'', 'Спостереження: [заповнити після перевірки]','']
    (reports/'sample-review.md').write_text('\n'.join(review),encoding='utf-8')
    card = [f"# Data card — CityGuide RAG",'',f"Джерело: [{d['repository']}]({SOURCE}); конфігурація `{d['configuration']}`, split `{d['split']}`, ревізія `{revision}`.",
            'Ліцензія: картка набору зазначає CC BY-SA 3.0 та GFDL. Автори — учасники Wikipedia; URL кожної статті веде до джерела та історії редагувань. Умови повторного використання: https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use. Змінені тексти поширюються на умовах відповідної CC BY-SA.', '',
            '## Відбір і підготовка','Тематична евристика за вступом статті (city, town, municipality, capital тощо); відбір у порядку джерела до досягнення цільового розміру. Нормалізація Unicode/UTF-8 і пробілів, видалення базової HTML-розмітки, відсів документів коротших за 100 символів.','',
            '| Показник | Значення |','|---|---:|',f'| Переглянуто статей джерела | {scanned} |', f'| Тематичний корпус до очищення | {len(raw)} |',f'| Після очищення | {len(cleaned)} |',f'| Відсіяно коротких | {len(raw)-len(cleaned)} |',f'| Чанків | {len(chunks)} |',f"| Середня довжина чанка, слів | {stats['average_chunk_words']} |",f'| Розмір / перекриття, слів | {size} / {overlap} |','',
            '## 20 найчастотніших слів','Без вилучення стоп-слів; підрахунок за очищеними документами (без повторів через перекриття чанків).','',', '.join(f'{w} ({n})' for w,n in top)+'.','',
            '## Обмеження','Англомовний знімок 2023 року; не охоплює всі міста, факти можуть застаріти. Евристика може включати сторонні статті або пропускати потрібні; відбір за порядком джерела не є репрезентативним. Короткі статті й кінцеві чанки можуть мати менше 250 слів. Фіксовані межі можуть розривати речення.','',
            '## Ручна перевірка','10 випадкових документів: `sample-review.md`. Висновок доповнюється після фактичної перевірки.','']
    (reports/'data-card.md').write_text('\n'.join(card),encoding='utf-8')
    (data/'ATTRIBUTION.md').write_text(f'# Attribution\n\nSource: {SOURCE}, `{d["configuration"]}`, revision `{revision}`.\n\nText by Wikipedia contributors; individual article URLs are included in every record and provide access to attribution/history. Dataset card: CC BY-SA 3.0 and GFDL. Reuse terms: https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use. Modified texts: normalized Unicode/whitespace, stripped basic HTML, split into chunks; distributed under applicable CC BY-SA terms.\n',encoding='utf-8')
    print('\n=== LAB 2 RESULTS ===')
    print(f'Scanned articles: {scanned}\nDocuments before cleaning: {len(raw)}\nDocuments after cleaning: {len(cleaned)}\nRemoved short documents: {len(raw)-len(cleaned)}\nChunks: {len(chunks)}\nAverage chunk length: {stats["average_chunk_words"]} words\nChunk size / overlap: {size} / {overlap} words')
    print('Top 20 words: '+', '.join(f'{w}={n}' for w,n in top))
    print('Output: data/ and reports/lab-2/')
    print('Open reports/lab-2/sample-review.md for the required manual review.')

if __name__ == '__main__':
    run()
