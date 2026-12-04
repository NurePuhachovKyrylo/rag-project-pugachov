# Лабораторна робота 2 — збір даних

Windows CMD, у корені наявного репозиторію:

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements-lab2.txt
python src/ingest.py
```

Використовуються параметри `config/project.json` із ЛБ1. Скрипт записує ревізію джерела у `reports/lab-2/stats.json`; для повторення можна передати `--revision SHA`. Стрімінг читає дані джерела до досягнення 600 очищених тематичних статей. Ручна перевірка: `reports/lab-2/sample-review.md` (10 повних текстів та поля спостережень). Заповнити висновки ручної перевірки в data card і звіті перед здачею.

Вихідні дані: `data/raw.jsonl`, `data/cleaned.jsonl`, `data/chunks.jsonl`, `data/ATTRIBUTION.md`. Метадані чанків: `chunk_id`, `doc_id`, `chunk_index` (від 0), `title`, `url`, `text`, `start_word`, `end_word` (не включається), `word_count`, `license`.

Звіт PDF і data card зберігати у `reports/lab-2/`. Після перевірки створити тег `lab-2`.
