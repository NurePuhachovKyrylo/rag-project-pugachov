# CityGuide RAG

Навчальна RAG-система для довідкових запитів про міста світу. Користувач ставить запитання англійською мовою через CLI; система шукає фрагменти статей і формує відповідь із посиланнями на них або повідомляє про недостатність контексту.

## Стан проєкту: лабораторна робота № 1

Підготовлено проєктне рішення, структуру каталогів і контекстну діаграму. Завантаження корпусу, побудова індексів і реалізація CLI заплановані на лабораторні роботи № 2–4, тестування — на № 5.

## Дані

- Джерело: [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), конфігурація `20231101.simple`, split `train`.
- План: 600 англомовних статей про міста й інші міські поселення. Тематичний відбір за вступним текстом статей (не готова категорія Wikipedia); фактичний обсяг і критерії відбору будуть зафіксовані в ЛБ2.
- Текст Wikipedia: CC BY-SA; для знімка враховуємо [умови Wikimedia](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use) (CC BY-SA 4.0), а картка набору також зазначає CC BY-SA 3.0/GFDL. При поширенні зберігаємо URL статей, зазначаємо джерело, ліцензію та здійснені зміни; дотримуємося умов ShareAlike.

## Технологічний стек та встановлення

Python 3.10+ (рекомендовано 3.11–3.13 за сумісністю пакетів), Git, Ollama, Qwen 2.5 3B, ChromaDB, sentence-transformers (`all-MiniLM-L6-v2`), rank-bm25, datasets, beautifulsoup4. ЛБ1 не потребує встановлення Python-пакетів.

Для наступних етапів у Windows CMD (у корені проєкту):

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install datasets beautifulsoup4
python -m pip install chromadb sentence-transformers
python -m pip install rank-bm25 ollama
ollama pull qwen2.5:3b
```

Офіційні інсталятори: [Python](https://www.python.org/downloads/), [Git](https://git-scm.com/download/win), [Ollama](https://ollama.com/download). Якщо модель вже завантажено, повторне завантаження не потрібне. Залежності встановлюються поступово; версії, фактично використані в експериментах, будуть зафіксовані на відповідних етапах.

## Структура

- `src/` — майбутні модулі прийому даних, ембедингів, пошуку та оцінювання.
- `config/project.json` — заплановані параметри системи.
- `docs/architecture.png` — контекстна діаграма; `architecture.dot` — її вихідний код.
- `reports/lab-1/` — звіт першої лабораторної роботи.

Кожна лабораторна фіксується окремим тегом `lab-1` … `lab-5`.
