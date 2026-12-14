"""
Exploratory analysis of the trust-gated agent with the H = 10 teacher, TGI10x_s1-10.

    python -B -m revision1.trust_explore        # run from code/, once every U9 job of TGI10x is done

On U9, TGI10x is compared with network_heuristic (its teacher) and with P10, under the net cost and the provision
view, with the statistics of S-TG1 to S-TG4 (revision1.trust_tests): the exact Wilcoxon signed-rank test of the 10 seed
differences against the teacher, the exact permutation test (all 184,756 splits) against P10, the instance-level
sign test, the two-level bootstrap intervals and the results per set. No Holm correction and no claim: every result
is exploratory, and the arm enters no test family. Inputs, cutoff and late-seed rule as in trust_tests.
Writes eval/trust/TGI10x.json atomically; a refusal writes nothing and exits with code 2.
"""

import json
import sys
from datetime import datetime
from types import SimpleNamespace

from revision1.make_sets import U9_SIZES
from revision1.settings import EVAL_DIR, SETS_DIR, TRAIN_DIR, atomic_write_text
from revision1.trust_tests import (AF, CUTOFF, H10, P10, PERM, WILCOXON, Refused, U9Data, arm_test, labels_of,
                                   min_seeds, plain, seeds)

PLAN = "exploratory analysis of the trust-gated agents with the H = 10 teacher"
TGI10X = seeds("TGI10x", 10)
COMPARISONS = [("net", H10, WILCOXON), ("prov", H10, WILCOXON), ("net", "P10", PERM), ("prov", "P10", PERM)]
STATUS = "exploratory: no Holm correction and no claim"


def run(root, cutoff=CUTOFF, late=None):
    late = datetime.now() >= cutoff if late is None else late
    needs = {"TGI10x": TGI10X, "P10": P10, H10: [H10], AF: [AF]}
    d = U9Data(root, cutoff, late)
    use, miss = d.arms(needs)
    d.read(labels_of(use))
    tests = [dict(arm_test(d, use, f"TGI10x vs {b} ({v})", v, "TGI10x", b, kind), status=STATUS)
             for v, b, kind in COMPARISONS]
    res = plain(dict(family="TGI10x", plan=PLAN, status=STATUS,
                     cutoff=cutoff.isoformat(timespec="minutes"), late_seed_rule=late,
                     late_seed_minimum={a: f"{min_seeds(len(x))} of {len(x)}" for a, x in needs.items()},
                     arms_used=use, missing_files={k: v for k, v in miss.items() if v}, n_instances=len(d.sid),
                     comparisons=tests, created=datetime.now().isoformat(timespec="seconds")))
    out = root.eval / "trust" / "TGI10x.json"
    if not atomic_write_text(out, json.dumps(res, indent=1)):
        raise SystemExit(f"could not write {out}")
    return res, out


def main():
    try:
        res, out = run(SimpleNamespace(eval=EVAL_DIR, sets=SETS_DIR, train=TRAIN_DIR, sizes=U9_SIZES))
    except Refused as e:
        print(e)
        sys.exit(2)
    print(f"\nTGI10x ({res['status']}); {res['n_instances']} U9 instances")
    for t in res["comparisons"]:
        if not t["completed"]:
            print(f"  {t['id']:30s} not completed: {t['reason']}")
            continue
        print(f"  {t['id']:30s} {t['test'][:4]} {len(t['seeds_A']):2d}v{len(t['seeds_B']):2d} "
              f"A {t['mean_A']:9.1f}  B {t['mean_B']:9.1f}  diff {t['mean_diff']:8.1f} ({100 * t['rel_diff']:6.2f}% of AF)"
              f"  CI [{t['ci_abs'][0]:.1f}, {t['ci_abs'][1]:.1f}]  W/L/T {t['wins']}/{t['losses']}/{t['ties']}"
              f"  p {t['p']:.4g}  exploratory")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
