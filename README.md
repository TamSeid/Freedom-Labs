# Freedom-Labs

Учебная лаборатория для студентов на базе бенчмарков MaaS-платформы.

Открытый набор скриптов для сравнения LLM- и ASR-моделей на платформе
[maas.cloud-native.kz](https://maas.cloud-native.kz), а также моделей других
провайдеров (OpenAI, Google, Anthropic) для сравнения. Три блока:

- **`math/`** — бенчмарк по математике (мультиязычный: en/ru/kk, multiple-choice)
- **`docs/`** — бенчмарк на понимание документов (вопрос-ответ по тексту, en/ru/kk)
- **`asr/`** — бенчмарк распознавания речи (WER/латентность на LibriSpeech)

Каждый блок можно запускать против моделей платформы (`run_qwen_*.py`) и/или
против моделей других провайдеров (`run_openai_*.py`, `run_google_*.py`,
`run_anthropic_*.py`) — для сравнения.

## Важно: чужие модели требуют свой ключ и свою оплату

Скрипты `run_qwen_*.py` используют ключ платформы maas.cloud-native.kz.

Скрипты `run_openai_*.py`, `run_google_*.py`, `run_anthropic_*.py` обращаются
**напрямую к API OpenAI / Google / Anthropic, а не к платформе maas.cloud-native.kz**.
Это **не наши модели** — платформа их не предоставляет и не оплачивает.
Чтобы их запускать, вам нужен **свой собственный** API-ключ от
соответствующего провайдера и **свой собственный оплаченный баланс**
(кредиты) на этом провайдере. Если у вас нет ключа/баланса для какого-то
провайдера — просто не запускайте соответствующие скрипты, остальные
работают независимо.

## Установка

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Настройка ключей

```bash
cp .env.example .env
```

Откройте `.env` и впишите:

- `MAAS_API_KEY` и `MAAS_BASE_URL` — ключ платформы (выдаётся курсом/платформой).
- `OPENAI_API_KEY` / `GOOGLE_API_KEY` / `ANTHROPIC_API_KEY` — **только если**
  вы хотите сравнивать со своими моделями этих провайдеров (см. предупреждение
  выше). Можно оставить пустыми, если не используете.

`.env` уже в `.gitignore` — никогда не коммитьте его и не публикуйте свои ключи.

## Математика (`math/`)

Тестовый набор (200 вопросов на язык, en/ru/kk) уже включён в
`math/testsets/`. Пересобрать его заново (например, с другим сидом) можно так:

```bash
cd math
python build_math_testset.py
```

Запуск одной модели на одном языке:

```bash
cd math
python run_qwen_math.py --model "qwen/qwen3.6-plus" --lang ru
python run_openai_math.py --model "gpt-5.4-mini" --lang en
python run_google_math.py --model "gemini-3.5-flash" --lang kk
python run_anthropic_math.py --model "claude-sonnet-5" --lang en
```

Полезные флаги: `--limit N` (проверить на первых N вопросах, для быстрой
проверки), `--concurrency N` (число параллельных запросов, по умолчанию 12).
Результаты сохраняются в `math/<provider>/results_<model>_<lang>.json`,
с точностью (accuracy) и средней задержкой в конце вывода.

## Документы (`docs/`)

Аналогично `math/`, но с тестом на понимание текста (30 вопросов на язык):

```bash
cd docs
python run_qwen_docs.py --model "qwen/qwen3.6-plus" --lang ru
python run_openai_docs.py --model "gpt-5.4-mini" --lang en
python run_google_docs.py --model "gemini-3.5-flash" --lang kk
python run_anthropic_docs.py --model "claude-sonnet-5" --lang en
```

## Распознавание речи (`asr/`)

Тестовый набор аудио **не включён в репозиторий** (файлы .wav слишком
большие) — соберите его локально перед первым запуском:

```bash
cd asr
python build_asr_testset.py --config clean --n-clips 100
```

Это скачает 100 клипов из LibriSpeech (`test-clean`) и сохранит их в
`asr/asr_testset/`. Затем:

```bash
python run_qwen_asr.py --model "qwen/qwen3-asr-flash"
python run_openai_asr.py --model "whisper-1"
python run_google_asr.py --model "gemini-2.5-flash"
```

Скрипт выводит WER (word error rate), среднюю задержку и RTF
(real-time factor). Результаты сохраняются в `asr/results_*.json`.

## Структура вывода

Все скрипты пишут промежуточный прогресс в JSON-файл после каждого запроса
(можно прервать в любой момент — результаты не потеряются) и печатают сводку
(accuracy/WER, задержка, число ошибок) в конце.

## Частые проблемы

- **`KeyError: 'MAAS_API_KEY'` и т.п.** — не создан `.env` (см. "Настройка ключей").
- **HTTP 401/403 от OpenAI/Google/Anthropic** — неверный или отсутствующий
  ключ этого провайдера, либо закончился баланс на аккаунте.
- **Долгая генерация / таймауты на `qwen-freedom`** — известная особенность
  этой конкретной модели платформы (проблема с надёжностью инфраструктуры,
  не с самим кодом).
