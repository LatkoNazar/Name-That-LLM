from pathlib import Path
import modal

app = modal.App("name-that-llm-qlora")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.5",
        "transformers>=4.48",
        "bitsandbytes>=0.45",
        "accelerate>=1.0",
        "scikit-learn",
        "pandas",
        "pyarrow",
        "scipy",
        "tqdm",
        "mlflow",
    )
    .add_local_dir("src", remote_path="/root/repo/src")
    .add_local_dir("scripts", remote_path="/root/repo/scripts")
    .add_local_file("data/raw/train.csv", remote_path="/root/repo/data/raw/train.csv")
)

vol = modal.Volume.from_name("ntl-data", create_if_missing=True)
hf_vol = modal.Volume.from_name("ntl-hf-cache", create_if_missing=True)


@app.function(
    image=image,
    gpu="T4",
    timeout=3600,
    volumes={"/vol": vol, "/hf": hf_vol},
)
def run_qlora(
    model: str = "Qwen/Qwen3-4B",
    n_layers: int = 24,
    fold: int = 0,
    stage1_rows: int = 800,
    stage1_epochs: int = 1,
    stage2_epochs: int = 4,
    batch_size: int = 8,
    grad_accum: int = 2,
    max_len: int = 320,
) -> dict:
    import os
    import subprocess
    from pathlib import Path

    os.chdir("/root/repo")
    Path("data/external").mkdir(parents=True, exist_ok=True)
    ext = Path("data/external/ntl_open_pool.parquet")
    if not ext.exists():
        os.symlink("/vol/ntl_open_pool.parquet", ext)

    cmd = [
        "python3",
        "-u",
        "scripts/train_two_stage_qlora.py",
        "--model", model,
        "--n-layers", str(n_layers),
        "--fold", str(fold),
        "--stage1-rows", str(stage1_rows),
        "--stage1-epochs", str(stage1_epochs),
        "--stage2-epochs", str(stage2_epochs),
        "--batch-size", str(batch_size),
        "--grad-accum", str(grad_accum),
        "--max-len", str(max_len),
    ]
    env = {**os.environ, "PYTHONPATH": "/root/repo", "PYTHONUNBUFFERED": "1", "HF_HOME": "/hf"}
    subprocess.run(cmd, env=env, check=True)
    hf_vol.commit()

    return {
        "preds": Path(f"artifacts/features/qlora_fold{fold}_preds.npz").read_bytes(),
        "ckpt": Path(f"artifacts/models/qlora_fold{fold}.pt").read_bytes(),
    }


@app.local_entrypoint()
def main(
    model: str = "Qwen/Qwen3-4B",
    n_layers: int = 24,
    fold: int = 0,
    stage1_rows: int = 800,
    stage1_epochs: int = 1,
    stage2_epochs: int = 4,
    batch_size: int = 8,
    grad_accum: int = 2,
):
    existing = {e.path for e in vol.listdir("/")}
    if "ntl_open_pool.parquet" not in existing:
        with vol.batch_upload() as batch:
            batch.put_file("data/external/ntl_open_pool.parquet", "ntl_open_pool.parquet")
    out = run_qlora.remote(
        model=model,
        n_layers=n_layers,
        fold=fold,
        stage1_rows=stage1_rows,
        stage1_epochs=stage1_epochs,
        stage2_epochs=stage2_epochs,
        batch_size=batch_size,
        grad_accum=grad_accum,
    )
    Path("artifacts/features").mkdir(parents=True, exist_ok=True)
    Path("artifacts/models").mkdir(parents=True, exist_ok=True)
    Path(f"artifacts/features/qlora_fold{fold}_preds.npz").write_bytes(out["preds"])
    Path(f"artifacts/models/qlora_fold{fold}.pt").write_bytes(out["ckpt"])
    print(f"Saved local artifacts for fold {fold}!")
