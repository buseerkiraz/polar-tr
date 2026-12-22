"""Run revision-pinned models sequentially on the locked private main benchmark."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOCK = ROOT / "private/final/experiment_lock_v1.json"
INPUT = ROOT / "private/final/main_items_v1.json"
SCORER = ROOT / "scripts/evaluation/score_continuations.py"
ALIASES = ("qwen", "eurollm", "mecellem")

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(*ALIASES, "all"), default="all")
    parser.add_argument("--device", choices=("mps", "cpu", "auto"), default="mps")
    args = parser.parse_args()
    lock = json.loads(LOCK.read_text())
    for path, key in [(INPUT,"input_sha256"),(SCORER,"scorer_sha256"),
                      (ROOT/"private/final/analysis_metadata_v1.csv","metadata_sha256")]:
        if sha(path) != lock[key]:
            raise SystemExit(f"Lock hash mismatch: {path}; stop before scoring.")
    chosen = [(alias, model) for alias, model in zip(ALIASES, lock["models"]) if args.model in ("all", alias)]
    for alias, model in chosen:
        dest = ROOT / model["output"]
        if dest.exists():
            raise SystemExit(f"Existing output folder: {dest}; select remaining model or preserve and rename failed run before retry.")
    for alias, model in chosen:
        print(f"Starting {alias}: {model['model']} ({model['role']})", flush=True)
        cmd = [sys.executable, str(SCORER), "--input", str(INPUT),
               "--output", str(ROOT/model["output"]), "--model", model["model"],
               "--revision", model["revision"], "--device", args.device,
               "--repeats", str(lock["repeats"])]
        subprocess.run(cmd, check=True)
    print("Selected runs passed; upload their run_metadata.json, continuation_scores.jsonl and item_scores.csv. Keep all results private.")
if __name__ == "__main__":
    main()
