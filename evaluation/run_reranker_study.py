"""
One command for the whole reranker study (after save_candidates.py):

  1. bake-off   -- all 6 rerankers on the saved candidates (CPU). Resumes the
                   latest unfinished run, so an interrupted run continues.
  2. Ollama     -- checks the local LLM is running; pulls the judge model if missing.
  3. judge      -- LLM judges every (question, top-3 answer) pair once. Resumable.
  4. score      -- strict Hit@3 vs useful@3 per reranker -> USEFUL.md
  5. human CSV  -- 50 judgments for you to label (never overwrites a filled file)

Run:   uv run python evaluation/run_reranker_study.py
After filling evaluation/judge_human_check.csv:
       uv run python evaluation/run_reranker_study.py --human
Options: --new (start a fresh bake-off), --skip-judge (bake-off only),
         --judge-model qwen2.5:7b
"""
import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation import judge_useful as ju          # noqa: E402
from evaluation import reranker_bakeoff as rb      # noqa: E402

OLLAMA_TAGS = "http://localhost:11434/api/tags"


def banner(text):
    print("\n" + "=" * 70 + f"\n{text}\n" + "=" * 70, flush=True)


def candidates_ready():
    missing = [f for f in rb.DEFAULT_FILES if not (rb.CACHE / f).exists()]
    for f in missing:
        print(f"Missing {f}. Run first:  uv run python evaluation/save_candidates.py")
    return not missing


def latest_unfinished_run():
    """Newest bake-off folder that doesn't have a result for every model yet."""
    runs = sorted(rb.RESULTS.glob("rerank_bakeoff_*_chars600"))
    for d in reversed(runs):
        done = {f.stem for f in d.glob("*.json") if not f.name.startswith("summary")}
        if not all(m.replace("/", "__") in done for m in rb.MODELS):
            return d
        return None          # newest run is complete -> start fresh only if asked
    return None


def latest_run():
    runs = sorted(rb.RESULTS.glob("rerank_bakeoff_*_chars600"))
    return runs[-1] if runs else None


def ollama_ready(model):
    import requests
    try:
        tags = requests.get(OLLAMA_TAGS, timeout=5).json()
    except Exception:
        print("Ollama is not running. Install it from https://ollama.com, open it, and run this command again.\n"
              "(The bake-off results above are already saved; they won't be re-run.)")
        return False
    names = {m.get("name", "") for m in tags.get("models", [])}
    if model in names or f"{model}:latest" in names:
        return True
    if not shutil.which("ollama"):
        print(f"Judge model '{model}' is not downloaded and the 'ollama' command isn't on PATH. Run:  ollama pull {model}")
        return False
    print(f"Downloading judge model '{model}' (one time, several GB)...", flush=True)
    return subprocess.run(["ollama", "pull", model]).returncode == 0


def human_csv_has_labels():
    if not ju.HUMAN_CSV.exists():
        return False
    with open(ju.HUMAN_CSV, encoding="utf-8-sig") as f:
        return any(r.get("your_label (2/1/0)", "").strip() for r in csv.DictReader(f))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run the whole reranker study with one command.")
    ap.add_argument("--new", action="store_true", help="start a fresh bake-off instead of resuming")
    ap.add_argument("--skip-judge", action="store_true", help="stop after the bake-off")
    ap.add_argument("--human", action="store_true", help="score your filled judge_human_check.csv")
    ap.add_argument("--judge-model", default=ju.DEFAULT_MODEL)
    args = ap.parse_args(argv)

    if args.human:
        return ju.cmd_score_human(SimpleNamespace(model=args.judge_model))

    if not candidates_ready():
        return 1

    banner("1/5  Reranker bake-off (CPU)")
    resume = None if args.new else latest_unfinished_run()
    if resume:
        print(f"Resuming {resume.name}")
        run_dir = rb.run(resume_dir=resume)
    elif not args.new and latest_run():
        run_dir = latest_run()
        print(f"Latest bake-off {run_dir.name} is complete; reusing it (use --new to re-run).")
    else:
        run_dir = rb.run()
    print(f"\nBake-off summary: {run_dir / 'SUMMARY.md'}")

    if args.skip_judge:
        return 0

    banner(f"2/5  Local LLM judge ({args.judge_model} via Ollama)")
    if not ollama_ready(args.judge_model):
        return 1

    banner("3/5  Judging top-3 answers (resumable)")
    j = SimpleNamespace(run=str(run_dir), model=args.judge_model, n=50, seed=42)
    if ju.cmd_judge(j) != 0:
        print("Judging stopped. Run the same command again to continue where it left off.")
        return 1

    banner("4/5  Useful@3 vs strict Hit@3")
    ju.cmd_score(j)

    banner("5/5  Your 50-row check")
    if human_csv_has_labels():
        print(f"{ju.HUMAN_CSV.name} already has your labels; not overwriting it.\n"
              f"Score it with:  uv run python evaluation/run_reranker_study.py --human")
    else:
        ju.cmd_export_human(j)
        print("When you've filled it in, run:  uv run python evaluation/run_reranker_study.py --human")

    banner("Done")
    print(f"Results: {run_dir}\n  SUMMARY.md  -- strict metrics, refusals, latency, decision rules 1-3\n"
          f"  USEFUL.md   -- useful@3 (rule 4)\nSend me both files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
