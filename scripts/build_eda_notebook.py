import json
from pathlib import Path

cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# Name That LLM — 01: EDA, Stylometry & Model Research\n",
            "\n",
            "Цей ноутбук призначений для досліджень (Research & Development):\n",
            "- Дослідницький аналіз даних (EDA) та розподіл класів\n",
            "- Аналіз стилометричних маркерів (довжина слів, em dash `—`, типографіка)\n",
            "- 5-Fold Prompt-Disjoint крос-валідація\n",
            "- Порівняння моделей: TF-IDF + Ridge vs Logistic Regression vs Sibling Re-Ranking"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import os, re, unicodedata\n",
            "from pathlib import Path\n",
            "import numpy as np\n",
            "import pandas as pd\n",
            "from scipy.special import softmax\n",
            "from scipy.sparse import hstack\n",
            "from sklearn.feature_extraction.text import TfidfVectorizer\n",
            "from sklearn.linear_model import LogisticRegression, RidgeClassifier\n",
            "from sklearn.model_selection import GroupKFold\n",
            "from sklearn.metrics import balanced_accuracy_score, accuracy_score\n",
            "from sklearn.preprocessing import StandardScaler\n",
            "from sklearn.pipeline import make_pipeline\n",
            "import warnings\n",
            "warnings.filterwarnings('ignore')\n",
            "\n",
            "# Визначення шляху до даних (автоматично знаходить raw або synthetic)\n",
            "CANDIDATES = [Path('/kaggle/input/name-that-llm'), Path('../data/raw'), Path('data/raw'), Path('../data/synthetic'), Path('data/synthetic')]\n",
            "DATA_DIR = next((p for p in CANDIDATES if (p / 'train.csv').is_file()), None)\n",
            "print(f'Використовуємо дані з: {DATA_DIR}')"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "LABELS = sorted([\n",
            "    'claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5',\n",
            "    'gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash',\n",
            "    'glm-5.3', 'glm-5.3-flash',\n",
            "    'gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra',\n",
            "    'kimi-k3', 'qwen3.8-max'\n",
            "])\n",
            "LABEL_TO_ID = {l: i for i, l in enumerate(LABELS)}\n",
            "ID_TO_LABEL = {i: l for i, l in enumerate(LABELS)}\n",
            "\n",
            "_LAB_PREFIXES = {'claude': 'anthropic', 'gemini': 'google', 'glm': 'zai', 'gpt': 'openai', 'kimi': 'moonshot', 'qwen': 'qwen'}\n",
            "LAB_OF = {m: next(lab for pre, lab in _LAB_PREFIXES.items() if m.startswith(pre)) for m in LABELS}\n",
            "train_df = pd.read_csv(DATA_DIR / 'train.csv', dtype=str, na_filter=False)\n",
            "train_df['text'] = train_df['text'].map(lambda t: unicodedata.normalize('NFC', t).strip())\n",
            "train_df['target'] = train_df['model'].map(LABEL_TO_ID)\n",
            "train_df['lab'] = train_df['model'].map(LAB_OF)\n",
            "\n",
            "print(f'Всього рядків: {len(train_df)}, Унікальних промптів: {train_df[\"prompt_id\"].nunique()}')\n",
            "train_df['model'].value_counts()"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 1. Стилометричний аналіз (Forensic Stylometry EDA)\n",
            "Дослідимо відбитки стилю різних сімейств моделей: довжина слів, наявність тире `—` та довжина речень."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "train_df['word_count'] = train_df['text'].map(lambda t: len(t.split()))\n",
            "train_df['char_count'] = train_df['text'].map(len)\n",
            "train_df['has_em_dash'] = train_df['text'].map(lambda t: '—' in t)\n",
            "\n",
            "print('Середня довжина тексту за лабораторіями:')\n",
            "print(train_df.groupby('lab')[['word_count', 'has_em_dash']].mean())"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 2. Сувора 5-Fold Prompt-Disjoint крос-валідація\n",
            "Розбиваємо суворо за `prompt_id` через `GroupKFold`, щоб модель не перенавчалася на тему промпта."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "gkf = GroupKFold(n_splits=5)\n",
            "y = train_df['target'].values\n",
            "groups = train_df['prompt_id'].values\n",
            "\n",
            "oof_probs = np.zeros((len(train_df), len(LABELS)))\n",
            "\n",
            "for fold, (tr_idx, val_idx) in enumerate(gkf.split(train_df, y, groups)):\n",
            "    X_tr_text = train_df['text'].iloc[tr_idx]\n",
            "    X_val_text = train_df['text'].iloc[val_idx]\n",
            "    y_tr, y_val = y[tr_idx], y[val_idx]\n",
            "    \n",
            "    vec_w = TfidfVectorizer(ngram_range=(1, 2), max_features=25000, sublinear_tf=True)\n",
            "    vec_c = TfidfVectorizer(ngram_range=(2, 5), max_features=35000, analyzer='char', sublinear_tf=True)\n",
            "    \n",
            "    X_tr = hstack([vec_w.fit_transform(X_tr_text), vec_c.fit_transform(X_tr_text)], format='csr')\n",
            "    X_val = hstack([vec_w.transform(X_val_text), vec_c.transform(X_val_text)], format='csr')\n",
            "    \n",
            "    clf = LogisticRegression(C=2.0, max_iter=1000, class_weight='balanced')\n",
            "    clf.fit(X_tr, y_tr)\n",
            "    oof_probs[val_idx] = clf.predict_proba(X_val)\n",
            "    \n",
            "    fold_ba = balanced_accuracy_score(y_val, np.argmax(oof_probs[val_idx], axis=1))\n",
            "    print(f'Fold {fold+1}/5 Balanced Accuracy: {fold_ba:.4f}')\n",
            "\n",
            "overall_ba = balanced_accuracy_score(y, np.argmax(oof_probs, axis=1))\n",
            "print(f'\\nOverall OOF Balanced Accuracy: {overall_ba:.4f}')"
        ]
    }
]

notebook = {
    "cells": cells,
    "metadata": {
        "language_info": {"name": "python", "version": "3.12"},
        "kernelspec": {"name": "python3", "display_name": "Python 3"}
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

Path("notebooks/01_eda_and_model_experiments.ipynb").write_text(json.dumps(notebook, indent=2), encoding="utf-8")
print("Generated 01_eda_and_model_experiments.ipynb")
