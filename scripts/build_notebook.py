import json
from pathlib import Path

cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# Kaggle: Name That LLM — Self-Contained Starter & Submission Notebook\n",
            "\n",
            "This notebook trains an end-to-end multi-view TF-IDF + Stylometry + Sibling Re-ranking ensemble and generates a fully compliant `submission.parquet` file.\n",
            "It is designed to run offline on Kaggle (CPU or GPU) within seconds on the public preview, and under 5 minutes on the hidden ~4,000 test set."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import os\n",
            "import re\n",
            "import unicodedata\n",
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
            "# Find input directory\n",
            "CANDIDATES = [Path('/kaggle/input/name-that-llm'), Path('data/raw'), Path('data/synthetic')]\n",
            "DATA_DIR = next((p for p in CANDIDATES if (p / 'train.csv').is_file()), None)\n",
            "if DATA_DIR is None:\n",
            "    raise FileNotFoundError('Dataset not found!')\n",
            "print(f'Using DATA_DIR: {DATA_DIR}')"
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
            "FAMILY_MEMBERS = {}\n",
            "for m in LABELS:\n",
            "    FAMILY_MEMBERS.setdefault(LAB_OF[m], []).append(m)\n",
            "\n",
            "print(f'Target classes ({len(LABELS)}): {LABELS}')"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "def normalize_text(text: str) -> str:\n",
            "    if not isinstance(text, str): return ''\n",
            "    return unicodedata.normalize('NFC', text).strip()\n",
            "\n",
            "train_df = pd.read_csv(DATA_DIR / 'train.csv', dtype=str, na_filter=False)\n",
            "test_df = pd.read_csv(DATA_DIR / 'test.csv', dtype=str, na_filter=False)\n",
            "train_df['text'] = train_df['text'].map(normalize_text)\n",
            "test_df['text'] = test_df['text'].map(normalize_text)\n",
            "train_df['target'] = train_df['model'].map(LABEL_TO_ID)\n",
            "\n",
            "print(f'Train samples: {len(train_df)}, unique prompts: {train_df[\"prompt_id\"].nunique()}')\n",
            "print(f'Test samples: {len(test_df)}')\n"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "MARKERS = [',','.', ';', ':', '!', '?','—','–','-','’','‘','“','”','\"',\"'\",'(',')','[',']','{','}','*','`','•','…','/','\\\\',':','\\t',' = ', ' e.g.', ' i.e.', 'However,','Overall,','In conclusion','Therefore,','Moreover,','First,','Finally,',' - ',': ', ' ; ', '  ']\n",
            "WORDS = ['the','and','but','that','which','with','into','from','for','you','your','our','we','I','it','its','they','their','there','this','these','those','however','therefore','moreover','although','because','perhaps','might','would','could','should','like','such','just','very','also','not','if','or','as','so','by','of','to','in','on','at','is','are','be','was','were','have','has','had','may','must','all','any','each','every','many','some','more','most','only','even','still','then','when','where','why','how','what','who']\n",
            "WRE = re.compile(r\"[A-Za-z]+(?:[’'][A-Za-z]+)?\")\n",
            "SRE = re.compile(r\"(?<=[.?!])\\s+\")\n",
            "\n",
            "def extract_single_text_features(t: str) -> np.ndarray:\n",
            "    s = WRE.findall(t); lo = [z.lower() for z in s]; n = max(len(s), 1); nt = max(len(t), 1)\n",
            "    lens = np.array([len(z) for z in s] or [0], dtype=np.float32)\n",
            "    sent_lens = np.array([len(WRE.findall(z)) for z in SRE.split(t) if z.strip()] or [0], dtype=np.float32)\n",
            "    base = [\n",
            "        np.log1p(n), np.log1p(nt), nt/n, len(set(lo))/n, float(np.mean(lens)), float(np.std(lens)),\n",
            "        float(np.mean(sent_lens)), float(np.std(sent_lens)), float(np.max(sent_lens)), float(np.mean(lens >= 8)),\n",
            "        sum(c.isupper() for c in t)/nt, sum(c.isdigit() for c in t)/nt, sum(ord(c) > 127 for c in t)/nt, sum(c.isspace() for c in t)/nt,\n",
            "        t.count('—')/n, t.count('“')/n\n",
            "    ]\n",
            "    base += [min(t.count(m)/n, 3.0) for m in MARKERS]\n",
            "    cnt = {}\n",
            "    for w in lo: cnt[w] = cnt.get(w, 0) + 1\n",
            "    base += [cnt.get(w, 0)/n for w in WORDS]\n",
            "    return np.array(base, dtype=np.float32)\n",
            "\n",
            "def extract_stylometry(texts):\n",
            "    return np.stack([extract_single_text_features(t) for t in texts])\n"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "print('Extracting Multi-View TF-IDF...')\n",
            "word_vec = TfidfVectorizer(ngram_range=(1, 2), max_features=30000, sublinear_tf=True, token_pattern=r'(?u)\\b\\w+\\b')\n",
            "char_vec = TfidfVectorizer(ngram_range=(2, 5), max_features=40000, analyzer='char', sublinear_tf=True, lowercase=False)\n",
            "\n",
            "X_tr_w = word_vec.fit_transform(train_df['text'])\n",
            "X_te_w = word_vec.transform(test_df['text'])\n",
            "X_tr_c = char_vec.fit_transform(train_df['text'])\n",
            "X_te_c = char_vec.transform(test_df['text'])\n",
            "\n",
            "X_tr = hstack([X_tr_w, X_tr_c], format='csr')\n",
            "X_te = hstack([X_te_w, X_te_c], format='csr')\n",
            "y_tr = train_df['target'].values\n",
            "\n",
            "print(f'TF-IDF feature shape: {X_tr.shape}')\n"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "print('Training Calibrated Logistic Regression...')\n",
            "clf_lr = LogisticRegression(C=2.0, max_iter=1000, class_weight='balanced', random_state=42)\n",
            "clf_lr.fit(X_tr, y_tr)\n",
            "probs_lr = clf_lr.predict_proba(X_te)\n",
            "\n",
            "print('Training Calibrated Ridge Classifier...')\n",
            "clf_ridge = RidgeClassifier(alpha=1.0, class_weight='balanced', random_state=42)\n",
            "clf_ridge.fit(X_tr, y_tr)\n",
            "d_ridge = clf_ridge.decision_function(X_te)\n",
            "probs_ridge = softmax(d_ridge * 1.5, axis=1)\n",
            "\n",
            "blend_probs = 0.5 * probs_lr + 0.5 * probs_ridge\n"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "def apply_sibling_style_residual(probs, train_texts, test_texts, y_train, max_alpha=0.08):\n",
            "    probs = probs.copy()\n",
            "    X_tr_s = extract_stylometry(train_texts)\n",
            "    X_te_s = extract_stylometry(test_texts)\n",
            "    for family, members in FAMILY_MEMBERS.items():\n",
            "        if len(members) <= 1: continue\n",
            "        m_idx = [LABELS.index(m) for m in members]\n",
            "        mask = np.isin(y_train, m_idx)\n",
            "        if sum(mask) < len(members) * 3: continue\n",
            "        loc_y = np.array([m_idx.index(y) for y in y_train[mask]])\n",
            "        pipe = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=500, class_weight='balanced', random_state=42))\n",
            "        pipe.fit(X_tr_s[mask], loc_y)\n",
            "        loc_log_p = pipe.predict_log_proba(X_te_s)\n",
            "        sub_p = probs[:, m_idx]\n",
            "        mass = sub_p.sum(axis=1, keepdims=True) + 1e-12\n",
            "        norm_p = sub_p / mass\n",
            "        updated = (1.0 - max_alpha) * norm_p + max_alpha * np.exp(loc_log_p)\n",
            "        probs[:, m_idx] = updated * mass\n",
            "    return probs / probs.sum(axis=1, keepdims=True)\n",
            "\n",
            "print('Applying Sibling Style Residual Re-Ranking...')\n",
            "final_probs = apply_sibling_style_residual(blend_probs, train_df['text'].values, test_df['text'].values, y_tr, max_alpha=0.08)\n",
            "preds = np.argmax(final_probs, axis=1)\n",
            "predicted_labels = [ID_TO_LABEL[p] for p in preds]\n"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "submission = pd.DataFrame({\n",
            "    'id': test_df['id'].values,\n",
            "    'model': predicted_labels,\n",
            "})\n",
            "output_path = Path('submission.parquet')\n",
            "submission.to_parquet(output_path, index=False)\n",
            "print(f'Generated {output_path} with {len(submission)} rows.')\n",
            "print(submission.head(10))\n"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Verification checks\n",
            "assert output_path.is_file(), 'File does not exist!'\n",
            "assert list(submission.columns) == ['id', 'model'], 'Column names incorrect!'\n",
            "assert len(submission) == len(test_df), 'Row count mismatch!'\n",
            "assert not submission['model'].isnull().any(), 'Contains null values!'\n",
            "assert set(submission['model']).issubset(set(LABELS)), 'Invalid label names!'\n",
            "print('\\n🎉 ALL VERIFICATION CHECKS PASSED SUCCESSFULLY!')\n"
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

out_file = Path("notebooks/name_that_llm_starter_and_submission.ipynb")
out_file.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
print(f"Wrote notebook to {out_file}")
