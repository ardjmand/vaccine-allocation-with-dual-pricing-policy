"""
Choose the better teacher HT for the guided agent GH.

    python -m revision1.choose_teacher      # run from code/, after the three V scores exist

Rule, fixed before the V scores of H = 20 and H = 30 existed: HT is the network heuristic
with the lowest mean net cost on V (30 instances x 2 paired episodes) among horizons
10, 20 and 30; a tie (relative difference <= 1e-6) goes to the shorter horizon.
Writes eval/teacher_choice.json, which jobs.py reads.
"""

import json

import pandas as pd

from revision1.settings import EVAL_DIR, atomic_write_text

CANDIDATES = {10: "network_heuristic", 20: "network_heuristic_H20", 30: "network_heuristic_H30"}


def main():
    ref = EVAL_DIR / "val" / "_reference"
    costs = {}
    for h, name in CANDIDATES.items():
        df = pd.read_csv(ref / f"{name}.csv")
        assert df.instance.nunique() == 30 and len(df) == 60, (name, len(df))
        costs[h] = float(df.total_cost.mean())
    best = min(costs.values())
    horizon = min(h for h, c in costs.items() if abs(c - best) <= 1e-6 * abs(best))
    out = {"horizon": horizon, "policy": CANDIDATES[horizon], "v_mean_net_cost": costs}
    atomic_write_text(EVAL_DIR / "teacher_choice.json", json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
