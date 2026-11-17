# Kaggle: Name That LLM — Повна специфікація змагання

## 1. Загальний огляд (Overview)
- **Назва:** Name That LLM – Identify the Model Behind the Text
- **Платформа:** [Kaggle Competition](https://www.kaggle.com/competitions/name-that-llm)
- **Спонсор:** Google LLC
- **Призовий фонд:** $50,000 ($5,000 кожній команді з топ-10 на Private Leaderboard)
- **Тип змагання:** Featured Code Competition (змагання коду через Kaggle Notebooks)
- **Ключові дедлайни:**
  - Дедлайн вступу / об'єднання команд: **6 січня 2027**
  - Фінальний дедлайн сабмітів: **13 січня 2027 23:59 UTC**
- **Обмеження:**
  - До 5 сабмітів на добу
  - 2 фінальні сабміти обираються для Private Leaderboard
  - 40% тестового сету — Public Leaderboard, 60% — Private Leaderboard

---

## 2. Задача (Task & Objective)
Задача — **Authorship Attribution (визначення авторства)** для генеративних текстових моделей. Дано короткий уривок тексту (пасаж обсягом від 36 до 274 слів, у середньому ~115 слів) без заголовків і форматування, згенерований однією з 18 frontier LLM на невідомий запит (unseen prompt).
Потрібно точно визначити, яка саме з 18 моделей згенерувала цей пасаж.

---

## 3. Цільові класи (18 Frontier Models від 6 лабораторій)

Моделі розбиті на 6 лабораторій (lab families):

| Лабораторія (Family) | Моделі (Target Labels) |
| :--- | :--- |
| **Anthropic** (5 моделей) | `claude-fable-5`, `claude-opus-4-6`, `claude-opus-4-8`, `claude-opus-5`, `claude-sonnet-5` |
| **OpenAI** (5 моделей) | `gpt-5.5`, `gpt-5.6-luna`, `gpt-5.6-sol`, `gpt-5.6-terra`, `gpt-6-astra` |
| **Google** (4 моделі) | `gemini-3.1-pro-preview`, `gemini-3.6-flash`, `gemini-3.7-flash`, `gemini-3.8-flash` |
| **Zhipu AI / Z.ai** (2 моделі) | `glm-5.3`, `glm-5.3-flash` |
| **Qwen / Alibaba** (1 модель) | `qwen3.8-max` |
| **Moonshot AI** (1 модель) | `kimi-k3` |

> **Алфавітний порядок міток (18 класів):**
> 1. `claude-fable-5`
> 2. `claude-opus-4-6`
> 3. `claude-opus-4-8`
> 4. `claude-opus-5`
> 5. `claude-sonnet-5`
> 6. `gemini-3.1-pro-preview`
> 7. `gemini-3.6-flash`
> 8. `gemini-3.7-flash`
> 9. `gemini-3.8-flash`
> 10. `glm-5.3`
> 11. `glm-5.3-flash`
> 12. `gpt-5.5`
> 13. `gpt-5.6-luna`
> 14. `gpt-5.6-sol`
> 15. `gpt-5.6-terra`
> 16. `gpt-6-astra`
> 17. `kimi-k3`
> 18. `qwen3.8-max`

---

## 4. Метрика оцінювання (Evaluation Metric)

Офіційна метрика: **Balanced Accuracy** (макро-усереднений recall):

$$\text{Balanced Accuracy} = \frac{1}{K} \sum_{k=1}^{K} \text{Recall}_k = \frac{1}{K} \sum_{k=1}^{K} \frac{TP_k}{TP_k + FN_k}$$

де $K = 18$ класів.

В Python (Scikit-Learn):
```python
from sklearn.metrics import balanced_accuracy_score

score = balanced_accuracy_score(y_true, y_pred)
```

- **Рівень випадкового вгадування (Random Guess):** $\frac{1}{18} \approx 0.0556$ (5.56%).
- **Рівень baseline моделей (TF-IDF + Ridge / Logistic Regression):** $\approx 0.32 - 0.38$.
- **Рівень трансформерів / GBDT стилометрії:** $\approx 0.40 - 0.55$.
- **Рівень SOTA ансамблів (DeBERTa-v3 / Qwen LoRA / Dual-DeBERTa + Sibling Re-Ranking):** $\approx 0.66 - 0.77+$.

---

## 5. Формат сабміту (Submission Format)

- **Файл:** `submission.parquet` (обов'язково формат Apache Parquet, не CSV!)
- **Колонки:**
  - `id`: унікальний строковий ідентифікатор рядка з тестового набору (зберігати як string, щоб не втрачати ведучі нулі, напр. `"00353fb1c541"`)
  - `model`: назва передбаченої моделі (один із 18 строкових лейблів)
- **Приклад структури:**
```
             id             model
0  00353fb1c541   claude-sonnet-5
1  005f5a9a6139     gpt-5.6-terra
2  0062a53d5487  gemini-3.8-flash
```

---

## 6. Правила Kaggle Code Competition
1. **Автономний запуск (Offline Mode):** ноутбук виконується з відключеним інтернетом (`Internet OFF`).
2. **Ліміт часу виконання:** максимум **9 годин** на запуск ноутбука на CPU або GPU (Nvidia P100 або 2x Nvidia T4).
3. **Дані під час тесту:** під час розробки та звичайного коміту у файлі `test.csv` є лише 3 тестові рядки-заглушки. Під час сабміту бекенд Kaggle підміняє `test.csv` на прихований набір (~4,000 рядків) і перезапускає весь ноутбук.
4. **Ліцензія даних:** CC BY-SA 4.0.
