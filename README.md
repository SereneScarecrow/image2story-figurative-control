# **Генерация повествования по изображению с контролем уровня образности**

Проект исследует, как vision-language модели генерируют повествование по изображению и насколько уровень образности текста управляется промптом. Для каждого изображения генерируются тексты несколькими моделями и промптами, затем оцениваются LLM-судьёй (GigaChat-2-Max) и частотным POS-анализом.

[Презентация проекта](https://docs.google.com/presentation/d/1M69SyBmZEYQcO9R8ipzXJgYwek2T2lqGqwfcMhRC7q0/edit?usp=sharing)

---

## Как запустить

### 1. Окружение и переменные в корне проекта

Склонируйте репозиторий и установите зависимости и билиотеку.

```powershell
cd C:\Users\user\PROJECTS\repos\image2story-figurative-control
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install -e .
```

Создайте файл .env. Для этого вам нужно получить GIGACHAT_API_KEY.

Для Ollama — локальный сервер на http://127.0.0.1:11434 (или OLLAMA_HOST).

### 2. Генерация

```powershell
.venv\Scripts\python.exe -m vlmexp.pipeline.generate_vlm configs/generation.yaml
```

### 3. Оценка

```powershell
.venv\Scripts\python.exe -m vlmexp.pipeline.evaluate configs/evaluation.yaml
```

### 4. Анализ

Тетрадка в notebooks/: чтение judgments.jsonl, сводные таблицы и хитмапы по моделям и промптам, случайная картинка с генерациями, POS-анализ.

## Структура проекта

```
image2story-figurative-control/
├── configs/
│   ├── generation.yaml      # сетка генерации: модели, промпты, сиды, датасет
│   └── evaluation.yaml      # настройки судьи: модель, промпт, схема, входные данные
├── data/
│   └── dataset/             # изображения (50 шт.)
├── prompts/
│   ├── generation_base.txt      # промпт генерации (базовый)
│   ├── generation_figurative.txt # промпт генерации (образный)
│   └── judge.txt                # промпт судьи ({{text}})
├── notebooks/
│   └── analysis.ipynb       # анализ результатов
├── results/
│   ├── exp1-generation_<timestamp>/   # generations.jsonl + manifest.json
│   └── exp1-judge_<timestamp>/        # judgments.jsonl + manifest.json
├── src/vlmexp/
│   ├── llm/
│   │   ├── base.py              # интерфейс LLMClient, Request, Response
│   │   ├── ollama_client.py     # бэкенд Ollama (локальные модели)
│   │   ├── gigachat_client.py   # бэкенд GigaChat (судья, поддерживает изображения)
│   │   └── prompts.py           # загрузка промптов с {{плейсхолдерами}}
│   └── pipeline/
│       ├── generate_vlm.py      # раннер генерации
│       └── evaluate.py          # раннер оценки судьёй
├── pyproject.toml
├── requirements.txt
└── README.md
```