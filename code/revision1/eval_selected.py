"""
Evaluation of the checkpoint chosen on V for one run.

    python -m revision1.eval_selected --run TGI30_s1 --set X_A --episodes 10

jobs.py creates these jobs together with the run's training job, after its selection job, so that the
launcher never finds every job done between a selection and the evaluations that follow it. The job reads
EVAL_DIR/selection/ppo_<run>.json and runs revision1.evaluate_sets with the other arguments as given plus
--checkpoint <selected_path> --label <run>. Without a selected checkpoint it exits non-zero.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from revision1 import evaluate_sets  # noqa: E402  (first: it hides CUDA before torch is imported)
from revision1.settings import EVAL_DIR, run_path  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="revision1.evaluate_sets on a run's selected checkpoint; "
                                             "every other argument goes to evaluate_sets")
    ap.add_argument("--run", required=True, help="run name without ppo_, e.g. TGI10_s1")
    args, rest = ap.parse_known_args()
    if any(a.split("=")[0] in ("--checkpoint", "--label") for a in rest):
        ap.error("--checkpoint and --label come from the selection file")
    f = EVAL_DIR / "selection" / f"ppo_{args.run}.json"
    ck = run_path(json.loads(f.read_text(encoding="utf-8")).get("selected_path")) if f.exists() else None
    if not ck:
        raise SystemExit(f"no selected checkpoint for {args.run} in {f}")
    sys.argv = [evaluate_sets.__file__] + rest + ["--checkpoint", ck, "--label", args.run]
    evaluate_sets.main()


if __name__ == "__main__":
    main()
