"""Launch the original simulation runner with explicit paper-condition settings."""

import argparse
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition", choices=["experience", "baseline", "instructions", "graft"])
    parser.add_argument("--mode", required=True, choices=["prehensile", "nonprehensile"])
    parser.add_argument("--run-id")
    parser.add_argument("--num-tasks", type=int)
    parser.add_argument("--vector-store-id", default=os.environ.get("GRAFT_VECTOR_STORE_ID"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print settings without API calls or simulation.")
    args = parser.parse_args()
    if args.resume and not args.run_id:
        parser.error("--resume requires --run-id")
    if args.num_tasks is not None and args.num_tasks < 1:
        parser.error("--num-tasks must be positive")
    retrieval = args.condition == "graft"
    if retrieval and not args.vector_store_id:
        parser.error("GRAFT requires --vector-store-id or GRAFT_VECTOR_STORE_ID")
    root = Path(__file__).resolve().parent.parent
    mode = args.mode
    experience = args.condition == "experience"
    datasets = {
        (True, "prehensile"): "170526_structured_prompts_40_test_samples_preh.csv",
        (True, "nonprehensile"): "130526_structured_prompts_40_test_samples_nonpreh.csv",
        (False, "prehensile"): "270526_structured_prompts_20_test_samples_preh.csv",
        (False, "nonprehensile"): "260526_structured_prompts_20_test_samples_nonpreh.csv",
    }
    prefix = "preh" if mode == "prehensile" else "nonpreh"
    run_id = args.run_id or f"{prefix}_{args.condition}_{datetime.now():%Y%m%d_%H%M%S}"
    command = [
        sys.executable, "-m", "graft.planning.runner",
        "--mode", mode, "--retrieval", "enabled" if retrieval else "disabled",
        "--input-csv", str(root / "data" / "tasks" / datasets[(experience, mode)]),
        "--num-tasks", str(args.num_tasks if args.num_tasks is not None else (40 if experience else 20)),
        "--max-iterations", "10" if experience else "1", "--run-id", run_id,
    ]
    if retrieval:
        command.extend(["--vector-store-id", args.vector_store_id])
    if args.resume:
        command.append("--resume")
    env = os.environ.copy()
    env["GRAFT_PROMPT_VARIANT"] = "common" if args.condition in {"experience", "baseline"} else "inference"
    env.setdefault("MPLBACKEND", "Agg")
    print(f"Condition: {args.condition}; prompt variant: {env['GRAFT_PROMPT_VARIANT']}", flush=True)
    if args.dry_run:
        print(subprocess.list2cmdline(command))
        return
    if not env.get("OPENAI_API_KEY"):
        parser.error("Set OPENAI_API_KEY before running new experiments")
    subprocess.run(command, cwd=root, env=env, check=True)


if __name__ == "__main__":
    main()
