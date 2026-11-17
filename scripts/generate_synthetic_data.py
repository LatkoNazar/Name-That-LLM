"""Generates realistic synthetic data matching the exact Kaggle competition format.

Useful for smoke testing pipelines, CI/CD, and offline local development.
"""

from pathlib import Path
import random
import pandas as pd
from src.labels import LABELS, LAB_OF

PROMPTS = [
    ("p001", "Explain the photoelectric effect and how Einstein resolved the ultraviolet catastrophe."),
    ("p002", "Describe how CRISPR-Cas9 performs targeted genomic editing in mammalian cells."),
    ("p003", "Analyze the geopolitical ramifications of semiconductor supply chain bottlenecks."),
    ("p004", "What are the computational differences between Dijkstra's algorithm and the Bellman-Ford algorithm?"),
    ("p005", "Discuss the existential themes in Dostoevsky's Crime and Punishment."),
    ("p006", "How does backpropagation through time compute gradients in recurrent neural networks?"),
    ("p007", "Explain the mechanism of cellular apoptosis and its role in cancer prevention."),
    ("p008", "Describe the mathematical foundation of public-key RSA cryptography."),
    ("p009", "What caused the Bronze Age Collapse around 1200 BCE in the Eastern Mediterranean?"),
    ("p010", "Analyze how fiscal policy interacts with monetary policy during a liquidity trap."),
]

# Stylistic seeds by lab
FAMILY_STYLE_SEEDS = {
    "anthropic": [
        "In examining this complex question, it is worth considering — first and foremost — the systemic principles at play.",
        "Perhaps the most insightful way to conceptualize this phenomenon is through its foundational mechanics, where nuance matters.",
        "While this perspective is widely held, a closer analysis reveals subtle trade-offs and structural implications.",
    ],
    "openai": [
        "To understand this topic clearly, we can break it down into several core aspects and mechanisms.",
        "In summary, this phenomenon plays a crucial role in modern science, illustrating how foundational rules dictate broader behavior.",
        "Overall, the significance of this concept lies in its ability to bridge theoretical principles with practical applications.",
    ],
    "google": [
        "At its core, the principle functions through dynamic interactions that optimize throughput and balance.",
        "Recent developments emphasize how rapid iteration and scalable frameworks redefine this problem space.",
        "Fundamentally, this process relies on key empirical constants observed across extensive testing.",
    ],
    "zai": [
        "This notable development underscores the systematic evolution of fundamental methods across disciplinary boundaries.",
        "From a structural standpoint, the underlying framework integrates distinct analytical modalities.",
    ],
    "qwen": [
        "Comprehensive investigation demonstrates that algorithmic efficiency depends heavily on boundary constraints and optimization paths.",
    ],
    "moonshot": [
        "A holistic exploration of this matter reveals that historical developments and technical innovations continuously inform one another.",
    ],
}


def generate_passage(prompt_text: str, model_name: str) -> str:
    lab = LAB_OF[model_name]
    seed_phrase = random.choice(FAMILY_STYLE_SEEDS[lab])
    
    # Specific stylistic markers
    em_dash = " — " if (lab in ["anthropic", "openai"] and random.random() < 0.6) else ", "
    connector = random.choice(["Furthermore,", "Moreover,", "Consequently,", "Notably,", "Specifically,"])
    reflection = f"{connector} the implications extend across multiple domains, illustrating how {model_name} conceptualizes complex topics."

    text = f"{prompt_text} {seed_phrase}{em_dash}{reflection}"
    return text


def main():
    dest_dir = Path("data/synthetic")
    dest_dir.mkdir(parents=True, exist_ok=True)
    random.seed(42)

    # 1. Generate train.csv
    train_rows = []
    row_id = 0
    for pid, ptext in PROMPTS:
        for model in LABELS:
            row_id += 1
            passage = generate_passage(ptext, model)
            train_rows.append({
                "id": f"{row_id:06d}",
                "prompt_id": pid,
                "text": passage,
                "model": model,
            })

    train_df = pd.DataFrame(train_rows)
    train_df.to_csv(dest_dir / "train.csv", index=False)
    print(f"Generated train.csv: {len(train_df)} rows across {len(PROMPTS)} prompts.")

    # 2. Generate test.csv (including exact 3 public fixture rows + unseen prompt rows)
    test_rows = [
        {"id": "00353fb1c541", "text": "In examining this question, it is worth considering — first and foremost — the systematic principles at play."},
        {"id": "005f5a9a6139", "text": "To understand this topic clearly, we can break it down into several core aspects and mechanisms."},
        {"id": "0062a53d5487", "text": "At its core, the principle functions through dynamic interactions that optimize throughput and balance."},
    ]
    # Add 20 extra test rows with k ≈ 2 passages per prompt
    for i in range(1, 11):
        unseen_prompt = f"Unseen prompt {i} addressing novel concepts in quantum entanglement and thermodynamics."
        for j in range(2):
            m = random.choice(LABELS)
            test_rows.append({
                "id": f"test_{i:02d}_{j:02d}",
                "text": generate_passage(unseen_prompt, m),
            })

    test_df = pd.DataFrame(test_rows)
    test_df.to_csv(dest_dir / "test.csv", index=False)
    print(f"Generated test.csv: {len(test_df)} rows.")

    # 3. Generate sample_submission.parquet
    sub_df = pd.DataFrame({
        "id": test_df["id"].values,
        "model": ["claude-sonnet-5"] * len(test_df),
    })
    sub_df.to_parquet(dest_dir / "sample_submission.parquet", index=False)
    print(f"Generated sample_submission.parquet: {len(sub_df)} rows.")


if __name__ == "__main__":
    main()
