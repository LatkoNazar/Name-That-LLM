import argparse
import os
import runpy
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SCRIPT_COMMANDS = {
    "cv": ("run_baseline_cv.py", "Run prompt-disjoint baseline CV"),
    "submit": ("make_submission.py", "Generate submission.parquet"),
    "validate": ("validate_submission.py", "Validate a submission file"),
    "fold0": ("eval_fold0_multidepth.py", "Fast Fold-0 multi-depth distributional eval"),
    "hierarchy": ("run_full_distributional_hierarchy.py", "Full distributional hierarchy CV"),
    "tune": ("tune_ensemble.py", "Tune ensemble weights"),
    "specialists": ("train_specialists.py", "Train provider specialists"),
    "blend": ("evaluate_fold_blend.py", "Evaluate fold blend"),
    "multimodal-cv": ("run_multimodal_oof.py", "Run full 5-fold multimodal OOF blend"),
    "cross-enc": ("train_pairwise_cross_encoder.py", "Train Two-Stage Pairwise Cross-Encoder"),
    "qlora": ("train_two_stage_qlora.py", "Train Two-Stage Prompt-Contrastive QLoRA"),
    "extract": ("extract_backbone.py", "Extract and cache multi-depth hidden states from a backbone"),
    "data": ("prepare_extended_data.py", "Prepare extended training data"),
}

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def _env(threads: int) -> dict:
    env = dict(os.environ)
    for v in THREAD_VARS:
        env.setdefault(v, str(threads))
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return env


def _run_script(name: str, extra: list, threads: int) -> int:
    path = ROOT / "scripts" / name
    for k, v in _env(threads).items():
        os.environ[k] = v
    sys.argv = [str(path), *extra]
    sys.path.insert(0, str(ROOT))
    try:
        runpy.run_path(str(path), run_name="__main__")
    except SystemExit as e:
        return int(e.code or 0)
    return 0


def _verify(mode: str) -> int:
    verify_sh = ROOT / ".agents/scripts/verify.sh"
    if verify_sh.exists():
        return subprocess.call([str(verify_sh), f"--{mode}"], cwd=ROOT, env=_env(2))
    return subprocess.call([sys.executable, "-m", "pytest", "tests", "-x", "-q"], cwd=ROOT, env=_env(2))


def _status() -> int:
    import json
    import shutil

    info = {}
    try:
        import torch

        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            info["gpu"] = {"name": torch.cuda.get_device_name(0), "free_gb": round(free / 2**30, 2), "total_gb": round(total / 2**30, 2)}
    except Exception:
        pass
    mem = {k: int(v.split()[0]) // 1024 for k, v in (l.split(":", 1) for l in Path("/proc/meminfo").read_text().splitlines()) if k in ("MemTotal", "MemAvailable", "SwapFree")}
    info["ram_mb"] = mem
    info["disk_free_gb"] = round(shutil.disk_usage(ROOT).free / 2**30, 1)
    feats = sorted(p.name for p in (ROOT / "artifacts/features").glob("*.npz"))
    info["cached_features"] = feats
    info["submission"] = (ROOT / "submission.parquet").exists()
    print(json.dumps(info, indent=2))
    return 0


def _strip(paths: list) -> int:
    script = ROOT / ".agents/scripts/strip_comments.py"
    if not script.exists():
        print("strip-comments is part of the local agent workflow and is not available.")
        return 1
    return subprocess.call([sys.executable, str(script), *(paths or ["src", "scripts", "tests"])], cwd=ROOT)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ntl", description="Name-That-LLM project CLI")
    p.add_argument("--threads", type=int, default=2, help="BLAS/OMP threads (RAM safety)")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, (_, help_) in SCRIPT_COMMANDS.items():
        sp = sub.add_parser(name, help=help_ + " (extra args are forwarded)")
        sp.add_argument("extra", nargs=argparse.REMAINDER)
    sp = sub.add_parser("verify", help="Run verification loop")
    sp.add_argument("mode", nargs="?", default="affected", choices=["affected", "full"])
    sub.add_parser("status", help="Show GPU/RAM/disk and cached features")
    sp = sub.add_parser("strip-comments", help="Remove # comments from Python sources")
    sp.add_argument("paths", nargs="*")
    return p


def main(argv=None) -> int:
    args, unknown = build_parser().parse_known_args(argv)
    raw = list(sys.argv[1:] if argv is None else argv)
    if args.cmd in SCRIPT_COMMANDS:
        args.extra = raw[raw.index(args.cmd) + 1 :]
    if args.cmd in SCRIPT_COMMANDS:
        extra = [a for a in args.extra if a != "--"]
        return _run_script(SCRIPT_COMMANDS[args.cmd][0], extra, args.threads)
    if args.cmd == "verify":
        return _verify(args.mode)
    if args.cmd == "status":
        return _status()
    if args.cmd == "strip-comments":
        return _strip(args.paths)
    return 2


if __name__ == "__main__":
    sys.exit(main())
