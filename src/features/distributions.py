"""Self-Normalizing Distributional Feature Engine for Name-That-LLM.

Extracts non-content probability distribution signatures:
1. Intrinsic Multi-Tokenizer Distributions (tiktoken o200k_base, SentencePiece, Qwen BPE):
   - BPE/SPM Rank (Token ID) quantiles & rank bucket histograms
   - Token byte/char length quantiles, histograms, and Shannon length entropy
   - First-half vs second-half trajectory drift & bigram burstiness
2. Multi-Tokenizer Markov Unigram & Structural Bigram Log-Likelihood Ratio (LLR) Distributions:
   - Learned from 226,191 Open Pool passages across all 18 models
   - Evaluates per-token unigram LLR quantiles and 401x401 structural bigram transition LLR quantiles
3. Dual-Spectrometer Self-Normalizing Causal LM Distributions (Qwen2.5-0.5B & GPT-2):
   - Fast-DetectGPT analytic curvature: fdg = sum(lp + H) / sqrt(sum(Var))
   - GLTR token rank histograms (top1, top5, top20, rank>=100, logrank_mean)
   - Pointwise Mutual Information (PMI) topic-cancelled trajectory: pmi_t = lp_t - log P_uni(w_t)
   - Split-Stream Structural (function words + punctuation) vs Content token distributions
   - Cross-Model Differential (Qwen2.5-0.5B minus GPT-2)
4. Two-Way Gaussian Prompt-vs-Model Decomposition (gauss.py WPCA + Ledoit-Wolf + EM repulsion).
"""

import time
import re
from pathlib import Path
from collections import Counter
import itertools
import numpy as np
import pandas as pd
import scipy.sparse as sp
import tiktoken
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from src.labels import LABELS, LABEL_TO_ID, ID_TO_LABEL, FAMILY_MEMBERS

FUNCTION_WORDS = set(
    "a an the and or but if while although because as so than that which who whom whose "
    "this these those it its they them their theirs he him his she her hers we us our ours "
    "you your yours i me my mine in on at to from with without for of by over under between "
    "through into about is are was were be been being have has had do does did can could "
    "will would shall should may might must not no nor all any some each every both either "
    "neither other another such only also just very too more most less least here there "
    "when where why how what whether then now still yet even much many few little".split()
)


def _extract_single_tokenizer_stats(token_id_lists, token_len_lists, n_chars_arr, vocab_scale=200000):
    rows = []
    q_levels = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]

    for toks, tok_lens, n_chars in zip(token_id_lists, token_len_lists, n_chars_arr):
        if not len(toks):
            toks = [0]
            tok_lens = [1.0]
        arr = np.asarray(toks, dtype=np.float64)
        tl = np.asarray(tok_lens, dtype=np.float64)
        n_tok = len(arr)

        log_ids = np.log1p(np.maximum(arr, 0))
        id_q = np.quantile(log_ids, q_levels)
        id_mean = log_ids.mean()
        id_std = log_ids.std()

        s = vocab_scale / 200000.0
        b0 = (arr < 256 * s).mean()
        b1 = ((arr >= 256 * s) & (arr < 2000 * s)).mean()
        b2 = ((arr >= 2000 * s) & (arr < 10000 * s)).mean()
        b3 = ((arr >= 10000 * s) & (arr < 50000 * s)).mean()
        b4 = ((arr >= 50000 * s) & (arr < 100000 * s)).mean()
        b5 = (arr >= 100000 * s).mean()

        len_q = np.quantile(tl, q_levels)
        len_mean = tl.mean()
        len_std = tl.std()
        len_max = tl.max()

        len_hist = [(tl == k).mean() for k in range(1, 9)] + [(tl >= 9).mean()]
        p_len = np.array([x for x in len_hist if x > 0])
        len_entropy = float(-(p_len * np.log(p_len)).sum())

        half = max(n_tok // 2, 1)
        id_drift = log_ids[:half].mean() - (log_ids[half:].mean() if n_tok > half else log_ids.mean())
        len_drift = tl[:half].mean() - (tl[half:].mean() if n_tok > half else tl.mean())

        uniq_ratio = len(set(toks)) / n_tok
        bigrams = list(zip(toks[:-1], toks[1:]))
        uniq_bi_ratio = len(set(bigrams)) / max(len(bigrams), 1)

        row = np.r_[
            n_tok, n_chars / n_tok, id_mean, id_std, id_q,
            b0, b1, b2, b3, b4, b5,
            len_mean, len_std, len_max, len_q, len_hist, len_entropy,
            id_drift, len_drift, uniq_ratio, uniq_bi_ratio,
        ]
        rows.append(row)
    return np.asarray(rows, dtype=np.float64)


def extract_multi_tokenizer_intrinsic_distributions(texts):
    """Extract 35 x 3 = 105 intrinsic distributional features across:
    1. OpenAI tiktoken (o200k_base)
    2. SentencePiece (microsoft/deberta-v3-small)
    3. Qwen BPE (Qwen/Qwen2.5-0.5B)
    """
    texts_str = [str(t) for t in texts]
    n_chars_arr = np.array([max(len(t), 1) for t in texts_str], dtype=np.float64)

    enc_tik = tiktoken.get_encoding("o200k_base")
    tik_ids = [enc_tik.encode(t) for t in texts_str]
    len_cache_tik = {}
    def get_tik_len(tid):
        if tid not in len_cache_tik:
            len_cache_tik[tid] = len(enc_tik.decode_single_token_bytes(int(tid)))
        return len_cache_tik[tid]
    tik_lens = [[get_tik_len(x) for x in seq] for seq in tik_ids]
    X_tik = _extract_single_tokenizer_stats(tik_ids, tik_lens, n_chars_arr, vocab_scale=200000)

    tok_spm = AutoTokenizer.from_pretrained("microsoft/deberta-v3-small")
    spm_ids = tok_spm(texts_str, add_special_tokens=False)["input_ids"]
    spm_vocab = tok_spm.get_vocab()
    id_to_spm_len = {v: len(k.replace("▁", "")) or 1 for k, v in spm_vocab.items()}
    spm_lens = [[id_to_spm_len.get(x, 3) for x in seq] for seq in spm_ids]
    X_spm = _extract_single_tokenizer_stats(spm_ids, spm_lens, n_chars_arr, vocab_scale=128000)

    tok_qwen = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
    qwen_ids = tok_qwen(texts_str, add_special_tokens=False)["input_ids"]
    qwen_vocab = tok_qwen.get_vocab()
    id_to_qwen_len = {v: len(k.replace("Ġ", "")) or 1 for k, v in qwen_vocab.items()}
    qwen_lens = [[id_to_qwen_len.get(x, 3) for x in seq] for seq in qwen_ids]
    X_qwen = _extract_single_tokenizer_stats(qwen_ids, qwen_lens, n_chars_arr, vocab_scale=152000)

    return np.hstack([X_tik, X_spm, X_qwen])


from src.models.markov_scorer import MultiClassMarkovScorer


def _is_structural_token(tok_str: str) -> bool:
    s = tok_str.strip().lower()
    if not s:
        return True
    if not any(c.isalnum() for c in s):
        return True
    return s in FUNCTION_WORDS


def _summarize_stream(lp, h, var, rank, q_levels=(0.10, 0.25, 0.50, 0.75, 0.90)):
    n = len(lp)
    if n == 0:
        return np.zeros(14, dtype=np.float64)
    q_lp = np.quantile(lp, q_levels)
    fdg = (lp + h).sum() / np.sqrt(var.sum())
    z = (lp + h) / np.sqrt(var)
    return np.array([
        lp.mean(), lp.std(), *q_lp,
        h.mean(), h.std(),
        fdg, z.mean(),
        np.log1p(rank).mean(),
        (rank == 0).mean(),
        (rank >= 100).mean(),
    ], dtype=np.float64)


@torch.no_grad()
def extract_self_normalizing_lm_distributions(
    texts,
    pool_texts_sample,
    model_name="Qwen/Qwen2.5-0.5B",
    batch_size=4,
    device="cuda",
    quant4=False,
):
    print(f"Extracting Self-Normalizing Distributions via {model_name} on {device}...")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    vocab_size = max(tok.vocab_size, len(tok)) + 512
    uni_counts = np.ones(vocab_size, dtype=np.float64)
    for t in pool_texts_sample:
        ids = tok.encode(str(t), add_special_tokens=False)
        for idx in ids:
            if idx < vocab_size:
                uni_counts[idx] += 1.0
    uni_logp_table = np.log(uni_counts / uni_counts.sum())

    struct_cache = {}
    def get_is_struct(tid: int) -> bool:
        if tid not in struct_cache:
            struct_cache[tid] = _is_structural_token(tok.decode([tid]))
        return struct_cache[tid]

    if quant4:
        from transformers import BitsAndBytesConfig

        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16,
        )
        lm = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb,
            device_map={"": 0},
        ).eval()
    else:
        lm = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        ).to(device).eval()

    all_features = []
    q_levels = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90]

    for start in range(0, len(texts), batch_size):
        batch_texts = [str(t) for t in texts[start : start + batch_size]]
        enc = tok(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=320,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device)
        att_mask = enc["attention_mask"].to(device)

        with torch.no_grad():
            logits_bf16 = lm(input_ids=input_ids, attention_mask=att_mask).logits

        for i, text_str in enumerate(batch_texts):
            valid_mask = att_mask[i, 1:].bool()
            n = int(valid_mask.sum().item())
            n_chars = max(len(text_str), 1)
            if n == 0:
                all_features.append(np.zeros(78, dtype=np.float64))
                continue

            seq_logits_raw = logits_bf16[i, :-1, :][valid_mask]
            seq_targets = input_ids[i, 1:][valid_mask]

            lp_chunks, h_chunks, m2_chunks, rk_chunks = [], [], [], []
            for c0 in range(0, n, 32):
                c1 = min(c0 + 32, n)
                cl = seq_logits_raw[c0:c1].float()
                ct = seq_targets[c0:c1]
                clp = torch.log_softmax(cl, dim=-1)
                cp = torch.exp(clp)
                ctlp = clp.gather(-1, ct.unsqueeze(-1)).squeeze(-1)
                lp_chunks.append(ctlp.cpu())
                h_chunks.append((-(cp * clp).sum(dim=-1)).cpu())
                m2_chunks.append(((cp * (clp ** 2)).sum(dim=-1)).cpu())
                rk_chunks.append(((clp > ctlp.unsqueeze(-1)).sum(dim=-1)).cpu())
                del cl, clp, cp, ctlp

            lp = torch.cat(lp_chunks).numpy().astype(np.float64)
            h = torch.cat(h_chunks).numpy().astype(np.float64)
            m2_i = torch.cat(m2_chunks).numpy().astype(np.float64)
            rank = torch.cat(rk_chunks).numpy().astype(np.float64)
            tids = seq_targets.cpu().numpy().astype(np.int64)

            var = np.maximum(m2_i - h * h, 1e-9)
            half = max(n // 2, 1)
            q_lp = np.quantile(lp, q_levels)
            q_ent = np.quantile(h, [0.10, 0.50, 0.90])

            fdg = (lp + h).sum() / np.sqrt(var.sum())
            surprise_mean = (-lp - h).mean()
            z_scores = (lp + h) / np.sqrt(var)

            base_27 = np.array([
                n, lp.mean(), lp.std(), *q_lp, lp.min(),
                h.mean(), h.std(), *q_ent,
                fdg, surprise_mean, z_scores.mean(), z_scores.std(),
                np.log1p(rank).mean(),
                (rank == 0).mean(), (rank < 5).mean(), (rank < 20).mean(), (rank >= 100).mean(),
                lp[:half].mean(), lp[half:].mean() if n > half else lp.mean(),
                -lp.sum() / n_chars / np.log(2),
            ], dtype=np.float64)

            uni_lp = np.array([uni_logp_table[min(x, vocab_size - 1)] for x in tids], dtype=np.float64)
            pmi = lp - uni_lp
            q_pmi = np.quantile(pmi, [0.10, 0.25, 0.50, 0.75, 0.90])
            pmi_fdg = (pmi + h).sum() / np.sqrt(var.sum())
            pmi_9 = np.array([
                pmi.mean(), pmi.std(), *q_pmi, pmi_fdg, (pmi > 0).mean()
            ], dtype=np.float64)

            is_struct = np.array([get_is_struct(int(x)) for x in tids], dtype=bool)
            is_cont = ~is_struct

            s_stats = _summarize_stream(lp[is_struct], h[is_struct], var[is_struct], rank[is_struct])
            c_stats = _summarize_stream(lp[is_cont], h[is_cont], var[is_cont], rank[is_cont])
            diff_stats = s_stats - c_stats

            row = np.r_[base_27, pmi_9, s_stats, c_stats, diff_stats]
            all_features.append(row)

    del lm
    torch.cuda.empty_cache()
    print(f"  Extracted 78 self-normalizing features from {model_name} in {time.time()-t0:.1f}s.")
    return np.vstack(all_features)


from src.features.prompt_clustering import cluster_prompts_by_embeddings, cluster_test_prompts
from legacy_tries.bayesian_typo import BayesianTypoEncoder, _extract_typo_categorical_states
from src.models.two_way_gaussian import fit_two_way_gaussian, log_softmax_np, score_two_way_gaussian


_RE_WORDS = re.compile(r"[A-Za-z]+")
_RE_CONTRACTIONS = re.compile(r"\b\w+(?:n['’]t|['’]ve|['’]re|['’]ll|['’]d|['’]m)\b")
_RE_POSSESSIVE = re.compile(r"\b\w+['’]s\b|\b\w+s['’](?!\w)")
_RE_ACADEMIC_CONN = re.compile(
    r"\b(?:however|moreover|furthermore|nonetheless|nevertheless|ultimately|consequently|therefore|thus|hence|whereas|albeit)\b"
)
_RE_HEDGES = re.compile(
    r"\b(?:perhaps|might|could|would|should|although|though|while|yet|still|rather|instead|indeed)\b"
)
_RE_LATINATE = re.compile(r"\b\w+(?:tion|sion|ment|ity|ance|ence|ism|ist|ive|ous|al)\b")
_RE_OF_GENITIVE = re.compile(r"\bof\s+(?:the|a|an|this|that|these|those|its|their|our|his|her)\b")
_RE_PREP_PHRASE = re.compile(r"\b(?:in|on|at|by|with|from|into|through|across|within|under|over)\s+(?:the|a|an)\b")


def extract_morphology_and_positional_anatomy(texts) -> np.ndarray:
    """Extract 32 morphological, contraction, discourse, and Opening-Hook vs Closing-Cadence features."""
    rows = []
    for raw in texts:
        t = str(raw)
        t_low = t.lower()
        n_chars = max(len(t), 1)
        words = _RE_WORDS.findall(t_low)
        n_words = max(len(words), 1)

        n_contr = len(_RE_CONTRACTIONS.findall(t_low))
        n_poss = len(_RE_POSSESSIVE.findall(t_low))
        n_conn = len(_RE_ACADEMIC_CONN.findall(t_low))
        n_hedge = len(_RE_HEDGES.findall(t_low))
        n_lat = len(_RE_LATINATE.findall(t_low))
        n_of_gen = len(_RE_OF_GENITIVE.findall(t_low))
        n_prep = len(_RE_PREP_PHRASE.findall(t_low))

        poss_vs_of_ratio = (n_poss + 0.5) / (n_of_gen + 0.5)

        w_lens = np.array([len(w) for w in words] if words else [4.0], dtype=np.float64)
        short_w_pct = (w_lens <= 3).mean()
        med_w_pct = ((w_lens >= 4) & (w_lens <= 7)).mean()
        long_w_pct = (w_lens >= 8).mean()
        very_long_w_pct = (w_lens >= 11).mean()
        w_len_mean = w_lens.mean()
        w_len_std = w_lens.std()

        sents = [s.strip() for s in re.split(r"[.!?]+", t) if s.strip()]
        n_sents = max(len(sents), 1)
        sent_w_counts = np.array([max(len(_RE_WORDS.findall(s)), 1) for s in sents] if sents else [n_words], dtype=np.float64)
        mean_sent_w = sent_w_counts.mean()
        std_sent_w = sent_w_counts.std() if len(sent_w_counts) > 1 else 0.0

        first_s = sents[0] if sents else t
        last_s = sents[-1] if sents else t
        first_w = sent_w_counts[0]
        last_w = sent_w_counts[-1]

        first_to_mean_ratio = first_w / max(mean_sent_w, 1.0)
        last_to_mean_ratio = last_w / max(mean_sent_w, 1.0)
        last_to_first_ratio = last_w / max(first_w, 1.0)

        first_toks = _RE_WORDS.findall(first_s.lower())
        first_word = first_toks[0] if first_toks else ""
        starts_art = float(first_word in {"the", "a", "an"})
        starts_prep = float(first_word in {"in", "on", "at", "across", "throughout", "during", "under", "within", "from", "by", "with"})
        starts_subord = float(first_word in {"when", "while", "as", "although", "though", "if", "because", "once", "before", "after"})
        starts_pron = float(first_word in {"it", "we", "they", "i", "you", "he", "she", "this", "that", "there", "these"})

        first_w_lens = np.mean([len(w) for w in first_toks]) if first_toks else w_len_mean
        last_toks = _RE_WORDS.findall(last_s.lower())
        last_w_lens = np.mean([len(w) for w in last_toks]) if last_toks else w_len_mean
        complexity_drift = last_w_lens - first_w_lens

        first_commas = first_s.count(",") / max(first_w, 1.0)
        last_commas = last_s.count(",") / max(last_w, 1.0)
        first_has_dash = float("—" in first_s or "–" in first_s)
        last_has_dash = float("—" in last_s or "–" in last_s)
        last_has_semi_col = float(";" in last_s or ":" in last_s)

        row = np.array([
            n_contr / n_words * 100,
            n_poss / n_words * 100,
            n_conn / n_words * 100,
            n_hedge / n_words * 100,
            n_lat / n_words * 100,
            n_of_gen / n_words * 100,
            n_prep / n_words * 100,
            poss_vs_of_ratio,
            short_w_pct,
            med_w_pct,
            long_w_pct,
            very_long_w_pct,
            w_len_mean,
            w_len_std,
            n_sents,
            mean_sent_w,
            std_sent_w,
            std_sent_w / max(mean_sent_w, 1.0),
            first_w,
            last_w,
            first_to_mean_ratio,
            last_to_mean_ratio,
            last_to_first_ratio,
            starts_art,
            starts_prep,
            starts_subord,
            starts_pron,
            complexity_drift,
            first_commas,
            last_commas,
            first_has_dash,
            last_has_dash,
            last_has_semi_col,
        ], dtype=np.float64)
        rows.append(row)
    return np.vstack(rows)


@torch.no_grad()
def extract_multidepth_hidden_states(
    texts,
    model_name: str = "Qwen/Qwen2.5-0.5B",
    layers=(2, 4, 6, 8, 12, 16, 20, 24),
    batch_size: int = 16,
    device: str = "cuda",
    truncate_layers: int = None,
    quant4: bool = False,
    revision: str = None,
) -> dict:
    """Extract mean-pooled intermediate hidden states at specified transformer depths.

    Uses the base transformer backbone (without the 152k vocabulary LM head) so peak VRAM
    is under 0.9 GB and all 2,699 passages run in ~12 seconds on RTX 3050.
    Excludes token 0 (attention sink, mask[:, 0] = 0) and applies per-layer RMS/LayerNorm.
    """
    from transformers import AutoModel

    print(f"Extracting Multi-Depth Hidden States {layers} from {model_name} on {device}...")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_name, revision=revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    kw = {
        "dtype": torch.bfloat16 if quant4 or torch.device(device).type == "cuda" else torch.float32,
        "revision": revision,
    }
    if truncate_layers is not None:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(model_name, revision=revision)
        cfg.num_hidden_layers = int(truncate_layers)
        if getattr(cfg, "layer_types", None):
            cfg.layer_types = cfg.layer_types[: int(truncate_layers)]
        kw["config"] = cfg
    if quant4:
        from transformers import BitsAndBytesConfig

        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
        )
        kw["device_map"] = {"": torch.device(device)}
        backbone = AutoModel.from_pretrained(model_name, **kw).eval()
    else:
        backbone = AutoModel.from_pretrained(model_name, **kw).to(device).eval()

    layer_buffers = {l: [] for l in layers}

    for start in range(0, len(texts), batch_size):
        batch_texts = [str(t) or tok.eos_token for t in texts[start : start + batch_size]]
        enc = tok(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=320,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device)
        att_mask = enc["attention_mask"].to(device)

        out = backbone(input_ids=input_ids, attention_mask=att_mask, output_hidden_states=True, use_cache=False)
        hs = out.hidden_states

        mask = att_mask.unsqueeze(-1).float()
        mask[:, 0, :] *= (att_mask.sum(dim=1) == 1).unsqueeze(-1)
        denom = torch.clamp(mask.sum(dim=1), min=1.0)

        for l in layers:
            h_l = hs[l].float()
            pooled = (h_l * mask).sum(dim=1) / denom
            pooled = (pooled - pooled.mean(dim=-1, keepdim=True)) / torch.clamp(pooled.std(dim=-1, keepdim=True), min=1e-6)
            layer_buffers[l].append(pooled.cpu().numpy().astype(np.float16))

    del backbone
    torch.cuda.empty_cache()
    result = {f"layer_{l}": np.vstack(layer_buffers[l]) for l in layers}
    print(f"  Extracted {len(layers)} depth layers (dim={result[f'layer_{layers[0]}'].shape[1]}) in {time.time()-t0:.1f}s.")
    return result


