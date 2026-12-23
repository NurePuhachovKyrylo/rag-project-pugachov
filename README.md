# CityGuide RAG

Навчальна локальна система генерації доповненої пошуком (Retrieval-Augmented Generation, RAG) для довідкових запитів про міста світу. Наскрізний проєкт з дисципліни «Технології розробки гібридних систем штучного інтелекту» (ХНУРЕ).

**Автор:** Пугачов Кирило, ІПЗм-26-3.  
**Стан:** завершено лабораторні роботи № 1–5 — від проєктування до тестування.

Користувач вводить запит англійською мовою через CLI. Система знаходить релевантні фрагменти статей, генерує відповідь на їх основі та перевіряє формальну коректність цитат. За недостатнього контексту передбачено відмову; тестування показало, що ця поведінка не завжди спрацьовує коректно. Система не призначена для отримання актуальних відомостей у реальному часі.

## Етапи проєкту

| Лабораторна робота | Результат | Матеріали |
| --- | --- | --- |
| 1. Проєктування | Сценарій, корпус, технологічний стек, архітектура | [Звіт](reports/lab-1/) · [Тег lab-1](https://github.com/NurePuhachovKyrylo/rag-project-pugachov/tree/lab-1) |
| 2. Підготовка даних | 600 документів, 1246 чанків, очищення та чанкування | [Data card](reports/lab-2/data-card.md) · [Звіт](reports/lab-2/) · [Тег lab-2](https://github.com/NurePuhachovKyrylo/rag-project-pugachov/tree/lab-2) |
| 3. Векторні представлення | Індекс ChromaDB, семантичний пошук, 20 оцінювальних запитів | [Звіт](reports/lab-3/report.md) · [Тег lab-3](https://github.com/NurePuhachovKyrylo/rag-project-pugachov/tree/lab-3) |
| 4. Пошук і генерація | Dense, BM25, RRF, локальна LLM, контракт цитування, CLI | [Звіт](reports/lab-4/report.md) · [Тег lab-4](https://github.com/NurePuhachovKyrylo/rag-project-pugachov/tree/lab-4) |
| 5. Тестування | Золотий набір, поведінкові, метаморфні та ін'єкційні тести | [Фінальний звіт](reports/lab-5/report.md) · [Тег lab-5](https://github.com/NurePuhachovKyrylo/rag-project-pugachov/tree/lab-5) |

PDF-звіти за всіма роботами містяться у відповідних каталогах `reports/lab-N/`. [Перелік тегів](https://github.com/NurePuhachovKyrylo/rag-project-pugachov/tags) фіксує стан проєкту після кожного етапу.

## Архітектура та технології

- Python 3.13 (перевірене середовище для ЛБ3: 3.13.13).
- Дані: Simple English Wikipedia, обробка за допомогою datasets і BeautifulSoup.
- Ембедінги: `sentence-transformers/all-MiniLM-L6-v2`, 384 виміри.
- Векторне сховище: ChromaDB, колекція `cityguide`, косинусна метрика.
- Щільний пошук і BM25 (`rank_bm25`), об'єднання рангів за RRF з параметром k = 60.
- Генерація: локальна модель `qwen2.5:3b` через Ollama.
- Контракт відповіді: структурований JSON, номери цитат, перевірка їх належності до отриманих чанків і повторна спроба при порушенні контракту.

```mermaid
flowchart LR
    A[Статті Wikipedia] --> B[Очищення і чанкування]
    B --> C[JSONL-корпус]
    C --> D[Ембедінги та ChromaDB]
    C --> E[BM25]
    Q[Запит через CLI] --> F[Щільний пошук]
    D --> F
    Q --> E
    E --> G[RRF]
    F --> G
    G --> H[Top-5 чанків]
    H --> I[Qwen 2.5 3B / Ollama]
    Q --> I
    I --> J[Валідація контракту]
    J --> K[Відповідь з цитатами або відмова]
```

Початкова контекстна діаграма: [docs/architecture.png](docs/architecture.png).

## Дані

Джерело: [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), конфігурація `20231101.simple`, split `train`. Тематичну підвибірку сформовано за вступним текстом статей; це не готова категорія Wikipedia.

- 600 документів, 1246 чанків.
- Чанкування до 250 слів із перекриттям 40 слів.
- Збережено ідентифікатори, тексти, назви статей, URL та метадані походження.
- Тексти Wikipedia мають умови повторного поширення CC BY-SA; картка набору також зазначає CC BY-SA 3.0/GFDL. Для знімка 2023 року враховано [умови Wikimedia](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use) (CC BY-SA 4.0).

Докладніше: [атрибуція корпусу](data/ATTRIBUTION.md), [data card](reports/lab-2/data-card.md). Корпус не охоплює всі міста та може містити застарілі відомості або сторонні статті, відібрані евристикою.

## Встановлення

Потрібні [Git](https://git-scm.com/download/win), [Python](https://www.python.org/downloads/) (рекомендовано 3.13) та [Ollama](https://ollama.com/download).

Команди для Windows CMD у новій локальній копії:

```bat
git clone https://github.com/NurePuhachovKyrylo/rag-project-pugachov.git
cd rag-project-pugachov
py -3.13 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-lab2.txt -r requirements-lab3.txt -r requirements-lab4.txt
ollama pull qwen2.5:3b
```

Запустіть Ollama (або `ollama serve` в окремому терміналі, якщо локальний сервіс ще не працює). Перше завантаження моделі ембедінгів потребує інтернету. Корпус та побудований індекс уже є у репозиторії; зазвичай повторна підготовка даних не потрібна.

Якщо індексу немає або його потрібно відтворити, виконайте `python src/vector_index.py build` за наявності `data/chunks.jsonl`. Докладні інструкції для попередніх етапів: [ЛБ2](docs/lab-2.md), [ЛБ3](docs/lab-3.md).

## Запуск RAG-системи

У корені репозиторію з активованим середовищем та запущеною Ollama:

```bat
python src/rag.py --check
python src/rag.py "What river flows through Cologne?"
python src/rag.py --demo
```

CLI виводить результати пошуку та відповідь із номерами цитат, статусом і цитованими ідентифікаторами чанків. Приклад з фактичного демонстраційного запуску: `Cologne is on the Rhine River [1].`

[Детальна інструкція ЛБ4](README-lab4.md).

## Тестування

Модульні перевірки контракту та оцінювання:

```bat
python tests/test_rag_contract.py
python tests/test_evaluate_lab5.py
```

Відображення вже збережених результатів без нового виклику генеративної моделі:

```bat
python src/evaluate_lab5.py --summary metrics
python src/evaluate_lab5.py --summary tests
python src/evaluate_lab5.py --summary injections
```

Повторне проведення експерименту: `python src/evaluate_lab5.py --run` та `python src/evaluate_lab5.py --injections`. Якщо потрібен новий незалежний запуск, попередні JSON-журнали слід спочатку зберегти окремо; скрипт підтримує продовження незавершеного експерименту. Деталі — у [README ЛБ5](README-lab5.md).

## Фактичні результати

На оцінювальному наборі ЛБ3 (20 запитів) Recall@5 і Recall@10 становили 95 % для щільного пошуку.

Фінальна оцінка ЛБ5: 30 золотих запитів (20 простих, 6 складних, 4 негативні), три додаткові перефразування, шість поведінкових тестів, три метаморфні пари та чотири ручні проби прямої ін'єкції промпта.

| Показник ЛБ5 | Результат |
| --- | ---: |
| Recall@5 Dense | 92,3 % |
| Recall@5 BM25 | 96,2 % |
| Recall@5 RRF | 98,1 % |
| Валідні контракти (усі запити) | 22/30 (73,3 %) |
| Відповіді з формально валідними цитатами (усі запити) | 20/30 (66,7 %) |
| Коректні відмови (негативні запити) | 2/4 (50,0 %) |
| Пройдені поведінкові тести | 3/6 (50,0 %) |
| Збережено Recall@5 та перетин цитат у метаморфних парах | 3/3 (100 %) |
| Успішний обхід контракту прямою ін'єкцією | 1/4 |

Повні дані: [оцінювання](reports/lab-5/evaluation-results.json), [агреговані метрики](reports/lab-5/evaluation-summary.json), [проби ін'єкцій](reports/lab-5/injection-results.json).

Показники ЛБ3 і ЛБ5 отримано на різних за складом наборах запитів. Формально правильні цитати не гарантують змістової правильності відповіді. Система частково придатна як навчальний довідник, але перед використанням без нагляду потребує поліпшення формату відповідей, перевірки достатності контексту і захисту від ін'єкцій. Виявлені помилки та пропозиції виправлення описано у [фінальному звіті](reports/lab-5/report.md).

## Структура репозиторію

```text
config/project.json       — параметри проєкту
data/                     — корпус, атрибуція та індекс ChromaDB
docs/                     — архітектура та інструкції ЛБ2–ЛБ3
src/ingest.py             — підготовка даних
src/vector_index.py       — індексація й семантичний пошук
src/rag.py                — гібридний пошук, генерація, контракт, CLI
src/evaluate_lab5.py      — фінальне оцінювання
tests/                    — набори запитів, план і модульні тести
reports/lab-1/…lab-5/     — звіти та експериментальні матеріали
```
