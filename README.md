# Name That LLM — Робочий простір змагання Kaggle

Автономне локальне середовище для змагання **[Kaggle: Name That LLM – Identify the Model Behind the Text](https://www.kaggle.com/competitions/name-that-llm)** ($50,000 Prize Pool, Google LLC).

---

## 📁 Структура проєкту

```text
Name-That-LLM/
├── README.md                                  # Цей огляд
├── docs/                                      # Повна документація змагання
│   ├── COMPETITION_SPEC.md                    # Огляд правил, дедлайнів, 18 моделей, метрики
│   ├── DATASET_AND_SECRETS.md                 # Структура даних, закон k≈2, правила валідації
│   ├── SOTA_METHODOLOGY_AND_MODELS.md         # Ієрархія моделей, стилометрія, sibling re-ranking
│   └── KAGGLE_SUBMISSION_GUIDE.md             # Як робити сабміти та уникати exception
├── data/
│   ├── raw/                                   # Офіційні дані з Kaggle (train.csv, test.csv)
│   └── synthetic/                             # Локальний валідаційний датасет для тестів
├── src/                                       # Модулі моделювання та фічерів
│   ├── cli.py                                 # Єдиний CLI-інтерфейс (./ntl)
│   ├── diagnostics.py                         # Звітність по метриках, Family BA, MLflow
│   ├── labels.py                              # 18 моделей, словники сімейств (6 лабораторій)
│   ├── metrics.py                             # Balanced Accuracy, Lab Accuracy, симуляція k≈2
│   ├── data.py                                # Завантаження, NFC нормалізація, GroupKFold
│   ├── features/
│   │   ├── tfidf.py                           # Multi-View TF-IDF (слова + символи)
│   │   ├── stylometry.py                      # 129 стилометричних маркерів
│   │   └── distributions.py                   # Токенізатори, Markov LLR, LM спектрометри, Multi-Depth WPCA
│   └── models/
│       ├── baselines.py                       # Calibrated Logistic Regression, Ridge, LightGBM
│       ├── two_stage_qlora.py                 # Two-Stage Prompt-Contrastive QLoRA + DA-MTL
│       └── sibling.py                         # Внутрішньородинне переранжування (Sibling Style)
├── scripts/                                   # Виконувані скрипти
│   ├── eval_fold0_multidepth.py               # Швидка оцінка на Fold 0
│   ├── train_two_stage_qlora.py               # Навчання Two-Stage QLoRA / Encoders
│   ├── extract_backbone.py                    # Кешування multi-depth шарів backbone
│   ├── run_baseline_cv.py                     # 5-фолдова Prompt-Disjoint валідація
│   ├── make_submission.py                     # Генерація валідного submission.parquet
│   └── validate_submission.py                 # Валідація сабміту на відповідність правилам
└── ntl                                        # CLI-обгортка (./ntl status|fold0|qlora|verify|...)
```

---

## ⚡ Швидкий старт (Offline / Local)

У проєкті вже налаштовано віртуальне середовище `.venv` із усіма бібліотеками (`scikit-learn`, `pandas`, `lightgbm`, `pyarrow`, `scipy`).

### 1. Перевірка пайплайну на синтетичних даних
Ви можете вже зараз запустити повну 5-фолдову крос-валідацію:
```bash
PYTHONPATH=. .venv/bin/python scripts/run_baseline_cv.py --data_dir data/synthetic
```

### 2. Генерація тестового сабміту
Створити готовий `submission.parquet`:
```bash
PYTHONPATH=. .venv/bin/python scripts/make_submission.py --data_dir data/synthetic
```

### 3. Перевірка валідності сабміту
```bash
PYTHONPATH=. .venv/bin/python scripts/validate_submission.py --sub submission.parquet --data_dir data/synthetic
```

---

## 📥 Завантаження офіційних даних змагання

Клієнт `kaggle` CLI вже встановлений і налаштований у системі (`~/.local/bin/kaggle`).

1. Увійдіть через веб-авторизацію:
   ```bash
   kaggle auth login
   ```
   *(Або покладіть ваш `kaggle.json` у `~/.kaggle/kaggle.json` з правами `chmod 600`).*
2. Прийміть правила на сторінці [Kaggle Rules](https://www.kaggle.com/competitions/name-that-llm/rules).
3. Запустіть завантаження:
   ```bash
   bash scripts/download_kaggle_data.sh
   ```
Дані otomatis розпакуються у папку `data/raw/` (`train.csv`, `test.csv`, `sample_submission.parquet`). Після цього пайплайн автоматично перемикається на реальні дані.

---

## 🎯 Головні інсайти для досягнення SOTA

1. **Закон $k \approx 2$ прихованого тесту:** у `train.csv` кожен промпт має 18 моделей, але в прихованому тесті — лише $\sim 2$ моделі на промпт. Оцінюйте модель з симуляцією $k=2$ (`src.metrics.simulate_k2_balanced_accuracy`), щоб бачити справжню кореляцію з Public Leaderboard ($r=0.91$).
2. **Ніколи не застосовувати Hard Hungarian Assignment:** не намагайтеся насильно розкласти тестові кластери на 18 унікальних моделей — це знижує скор на `-0.025` LB.
3. **Prompt-Disjoint Split:** завжди діліть дані через `GroupKFold` за колонкою `prompt_id`.
4. **Двоетапність (Лабораторія $\rightarrow$ Модель):** моделі однієї родини схожі, тому застосування стилометричного Sibling Re-Ranking (`src.models.sibling`) дає стабільний приріст.
