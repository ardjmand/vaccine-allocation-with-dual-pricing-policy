"""
Identity checks of the network heuristic at short horizons on sampled Set A states.

    python -B -m revision1.horizon_identity             # run; one part file per instance, a restart skips finished ones
    python -B -m revision1.horizon_identity --summary   # rebuild horizon_identity.json from the part files only

States: every decision epoch of test episode 0 of each of the 100 Set A instances, under three behaviour
policies (all-free, all-paid and the network heuristic with H = 10), so that the states span the range of free
designation. In each state the network heuristic with H = 1 and with H = 2 is asked for its action; it never
acts. Episode 0 uses the paired test seed (episode_seed_for(instance seed, 0)), so the behaviour episode must
reproduce the stored test cost of that policy exactly: this checks that the states are those of the evaluation.

Writes RUN/eval/summary/horizon_identity/<instance>.csv (one row per behaviour policy and epoch) and
RUN/eval/summary/horizon_identity.json. CPU only, one thread, as revision1.evaluate_sets. Set A was opened
before the analysis plan; the check is about the heuristic, not about a comparison of policies.
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # the simulator's random numbers depend on the device
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rl.evaluation import Evaluator, episode_seed_for  # noqa: E402
from rl.policies import get_policy  # noqa: E402
from revision1.evaluate_sets import load_set  # noqa: E402
from revision1.settings import EVAL_DIR, atomic_write_text  # noqa: E402

SET = "set_A_main"
EPISODE = 0
BEHAVIOUR = ["all_free", "all_paid", "network_heuristic"]
SHADOWS = {"H1": "network_heuristic_H1", "H2": "network_heuristic_H2"}
OUT_DIR = EVAL_DIR / "summary" / "horizon_identity"
SUMMARY_FILE = EVAL_DIR / "summary" / "horizon_identity.json"


def bits(action):
    return "".join(str(int(a)) for a in np.asarray(action))


class Shadows:
    """Acts as `policy`; at each decision records what each shadow policy would choose in the same state, and
    how many groups have no susceptible member (where the H = 1 rule breaks a tie)."""

    def __init__(self, policy, shadows):
        self.policy, self.shadows, self.name = policy, shadows, policy.name
        self.records = []

    def reset(self):
        self.policy.reset()
        for s in self.shadows.values():
            s.reset()
        self.records = []

    def get_action(self, obs, env):
        from params import COMPARTMENT_S
        sim = env.sim_env
        s_by_group = torch.zeros(sim.K).scatter_add_(0, sim.group_assignment.cpu(), sim.data.x[:, COMPARTMENT_S].cpu())
        rec = {k: bits(s.get_action(obs, env)) for k, s in self.shadows.items()}
        rec["groups_without_S"] = int((s_by_group == 0).sum())
        rec["S_by_group"] = ";".join(str(int(v)) for v in s_by_group.tolist())
        self.records.append(rec)
        return self.policy.get_action(obs, env)


def run():
    ps = load_set(SET)
    ev = Evaluator(ps, device=torch.device("cpu"), verbose=False)
    shadows = {k: get_policy(v) for k, v in SHADOWS.items()}
    done = 0
    for prob in ps:
        out = OUT_DIR / f"{prob.problem_id}.csv"
        if out.exists():
            done += 1
            continue
        rows = []
        for b in BEHAVIOUR:
            pol = Shadows(get_policy(b), shadows)
            env = prob.create_env(device=torch.device("cpu"))
            e = ev.evaluate_episode(pol, env, seed=episode_seed_for(prob.seed, EPISODE), store_actions=True)
            part = pd.read_csv(EVAL_DIR / "sets" / SET / "test" / b / f"{prob.problem_id}.csv")
            stored = float(part.loc[part["episode"] == EPISODE, "total_cost"].iloc[0])
            for m, (act, rec) in enumerate(zip(e.actions, pol.records)):
                rows.append(dict(instance=prob.problem_id, behaviour=b, epoch=m, action=bits(act), **rec,
                                 total_cost=e.total_cost, stored_cost=stored))
        if not atomic_write_text(out, pd.DataFrame(rows).to_csv(index=False)):
            raise SystemExit(f"could not write {out}")
        done += 1
        print(f"{prob.problem_id}: {len(rows)} states ({done}/{len(ps)} instances)", flush=True)


def summary():
    files = sorted(OUT_DIR.glob("*.csv"))
    df = pd.concat([pd.read_csv(f, dtype={"action": str, "H1": str, "H2": str, "S_by_group": str}) for f in files],
                   ignore_index=True)
    k = df["H1"].str.len()
    paid1, paid2 = df["H1"] == k.map(lambda n: "0" * n), df["H2"] == k.map(lambda n: "0" * n)
    # First claim of the proposition: every group with S_g > 0 is designated paid (a free group has no S)
    s_pos = df["S_by_group"].str.split(";").map(lambda v: [int(x) > 0 for x in v])
    paid_where_s = pd.Series([not any(a == "1" and s for a, s in zip(h, sp)) for h, sp in zip(df["H1"], s_pos)],
                             index=df.index)
    exceptions = df.loc[~paid1, ["instance", "behaviour", "epoch", "H1", "S_by_group"]]
    ep = df.groupby(["instance", "behaviour"])[["total_cost", "stored_cost"]].first()
    by_b = {b: dict(states=int(g.shape[0]), h1_all_paid=int(paid1[g.index].sum()),
                    h2_all_paid_share=float(paid2[g.index].mean()))
            for b, g in df.groupby("behaviour")}
    res = dict(
        set=SET, episode=EPISODE, behaviour=BEHAVIOUR, n_instances=int(df["instance"].nunique()),
        n_states=int(len(df)), epochs_per_episode=dict(min=int(df.groupby(["instance", "behaviour"]).size().min()),
                                                       max=int(df.groupby(["instance", "behaviour"]).size().max())),
        h1_all_paid=int(paid1.sum()), h1_identity_holds=bool(paid1.all()),
        h1_paid_in_every_group_with_S=int(paid_where_s.sum()), h1_first_claim_holds=bool(paid_where_s.all()),
        h1_not_all_paid_states=exceptions.to_dict("records"),
        h2_all_paid=int(paid2.sum()), h2_all_paid_share=float(paid2.mean()),
        h2_free_groups_when_not_all_paid=float(df.loc[~paid2, "H2"].str.count("1").mean()) if (~paid2).any() else 0.0,
        states_with_a_group_without_S=int((df["groups_without_S"] > 0).sum()), by_behaviour=by_b,
        episodes_reproduce_stored_cost=bool(np.allclose(ep["total_cost"], ep["stored_cost"], rtol=1e-12, atol=1e-9)),
        max_abs_cost_difference=float((ep["total_cost"] - ep["stored_cost"]).abs().max()),
        notes=["H1 = network heuristic with H = 1 (one Euler step), the subject of the proposition in Supplementary "
               "Section S2; H2 = the heuristic with H = 2.",
               "A group with no susceptible member gets no dose under either designation, so its designation does "
               "not change the predicted cost; the heuristic's float32 cost sum then decides it by rounding. The "
               "states listed in h1_not_all_paid_states are of this kind when h1_first_claim_holds is true.",
               "Set A test episode 0; Set A was opened before the analysis plan."])
    if not atomic_write_text(SUMMARY_FILE, json.dumps(res, indent=2)):
        raise SystemExit(f"could not write {SUMMARY_FILE}")
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true", help="only rebuild the summary from the part files")
    args = ap.parse_args()
    torch.set_num_threads(1)
    if not args.summary:
        run()
    summary()


if __name__ == "__main__":
    main()
