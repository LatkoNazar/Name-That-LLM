import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.features.distributions import extract_multidepth_hidden_states


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--layers", default="2,4,6,8,10,12,16")
    ap.add_argument("--truncate", type=int, default=None)
    ap.add_argument("--quant4", action="store_true")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--data", default="data/raw/train.csv")
    a = ap.parse_args()
    texts = pd.read_csv(a.data)["text"].astype(str).values
    layers = tuple(int(x) for x in a.layers.split(","))
    t0 = time.time()
    hs = extract_multidepth_hidden_states(
        texts, model_name=a.model, layers=layers, batch_size=a.batch,
        device="cuda" if torch.cuda.is_available() else "cpu",
        truncate_layers=a.truncate, quant4=a.quant4,
    )
    out = Path(f"artifacts/features/{a.name}_multidepth.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **hs)
    print(f"saved {out} in {time.time()-t0:.0f}s, peak VRAM {torch.cuda.max_memory_allocated()/2**30:.2f} GB")


if __name__ == "__main__":
    main()
