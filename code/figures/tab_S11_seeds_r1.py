"""
Supplement Section S11 (revision 1): per-seed results on Set A and the two seed-level tests of the
training curves.

    python -B -m figures.tab_S11_seeds_r1        (from code/)

Reads RUN/eval/summary/setA_seeds.csv, curve_steps.json and curve_tests.json, the
all-free part files of Set A (figure_utils.load_parts) and, for the checkpoint of each evaluated seed, the
selection file RUN/eval/selection/ppo_<label>.json (the checkpoint chosen on V; the checkpoints at matched steps
are in MATCHED). The ten trust-gated agents come from r2p_setA_seeds.csv (revision1.r2p_setA). Writes to
exhibits/tables/:
  tab_S11_seeds_main_r1      the arms trained for 150,000 steps
  tab_S11_seeds_variants_r1  the arms of the design, setting and encoder comparisons (100,000 steps)
  tab_S11_curve_tests_r1     exact Mann-Whitney tests of Guided PPO against Pure PPO (five seeds each)
Every row is Set A, which is data seen before the analysis plan.
"""

import pandas as pd

from figures import figure_utils as fu
from figures.table_utils_r1 import SUMMARY_DIR, load_json, num, pval, tex_name, write_table

# no-teacher control: not run on Set A
MAIN_ARMS = ["G", "GN", "P", "PN", "TGI30", "GH", "SH150", "PENT05", "PLR3", "PEP4", "T21a"]
QUALIFIER = {"G": "agents 1--5", "GN": "agents 6--10", "P": "agents 1--5", "PN": "agents 6--10"}
# Table S11.1 shows the H = 30-teacher arm (GH) next to the H = 10 arm, so both carry their teacher: the original and the new guided agents are "Guided PPO (H = 10 teacher)".
ARM_NAME = {"G": "G10_teacher", "GN": "G10_teacher"}
VARIANT_ARMS = ["G100", "P100", "PRIOR", "NOISY", "KLc", "KICK", "BCT", "DAG", "SHAPE",
                "LAM03", "LAM3", "ANN30", "ANN80", "TEMP05", "TEMP2", "MLP", "MLPDEG", "GAT", "PMLP"]


MATCHED = {**{f"G100_s{i}": 100_352 for i in range(1, 6)}, "P100_s5": 61_440}   # jobs.py: matched-step checkpoints


def checkpoint_step(label):
    """Training steps of the checkpoint that the Set A evaluation of this label used: the checkpoint chosen on V
    (eval/selection), or the matched-step checkpoint of jobs.py."""
    if label in MATCHED:
        return MATCHED[label]
    return int(load_json(fu.REV_EVAL_DIR / "selection" / f"ppo_{label}.json")["selected_step"])


def all_free_means():
    af = fu.load_parts("set_A_main", ["all_free"])
    return {n: float(af[af["episode"] < n].groupby("instance")["net_cost"].mean().mean()) for n in (5, 10)}


def seed_table(seeds, arms, selected, af, name, label, caption, extra_note=""):
    body = [r"Arm & Agent & \makecell[r]{Checkpoint\\(steps)} & Episodes & \makecell[r]{Net\\cost} & "
            r"\makecell[r]{Provision\\cost} & \makecell[r]{Share\\free} \\",
            r"\midrule"]
    for arm in arms:
        rows = seeds[seeds["row"] == arm]
        rows = rows.iloc[rows["label"].map(lambda lab: int(lab.rsplit("_s", 1)[1])).argsort(kind="stable").to_numpy()]
        for i, (_, r) in enumerate(rows.iterrows()):
            k = int(r["label"].rsplit("_s", 1)[1])
            step = checkpoint_step(r["label"])
            if r["label"] in selected:   # the evaluated checkpoint is the one chosen on V
                assert selected[r["label"]]["step"] == step, r["label"]
            # An agent group's label runs over its first two rows ("Guided PPO (H = 10 teacher)," then "original
            # agents"), so that the longer name keeps the table within the text width.
            parts = [tex_name(ARM_NAME.get(arm, arm)) + ",", QUALIFIER[arm]] if arm in QUALIFIER else [tex_name(arm)]
            assert len(rows) >= len(parts)
            body.append(f"{parts[i] if i < len(parts) else ''} & {k} & {num(step)} & {int(r['n_episodes'])} & "
                        f"{num(r['mean_net'])} & {num(r['mean_provision'])} & {num(r['free_frac'], 2)} \\\\")
    episodes = sorted({int(n) for n in seeds[seeds["row"].isin(arms)]["n_episodes"]}, reverse=True)
    defs = (r"Share free: as in Table~\ref{tab:supp_seeds_main}. " if label != "tab:supp_seeds_main" else
            "Share free: mean of the per-episode shares. ")
    note = ("All free costs " + " and ".join(f"{num(af[n])} (episodes 0--{n - 1})" for n in episodes)
            + " in both views. " + defs + extra_note)
    write_table(name, caption, label, "\n".join(body), "llrrrrr", note=note.strip())


def curve_test_table(seeds):
    t = load_json(SUMMARY_DIR / "curve_tests.json")
    g, p = [f"G_s{k}" for k in range(1, 6)], [f"P_s{k}" for k in range(1, 6)]
    measures = [("share_free", r"\makecell[l]{Share free\\on Set A}", lambda v: num(v, 2)),
                ("steps_to_all_free_on_V", r"\makecell[l]{Steps until the net\\cost on V falls\\below all free}",
                 lambda v: "never" if v == "never" else num(v))]
    # Table S11.1 prints the per-episode mean of the share free; this table pools the group-epochs (plan 12.8)
    pooled, ep = t["tests"]["share_free"], t["tests"]["share_free"]["episode_mean_check"]
    per_ep = seeds.set_index("label")["free_frac"]
    assert all(abs(per_ep[lab] - ep["values"][lab]) < 1e-9 for lab in g + p) and ep["same_ranks"]
    printed = {lab: round(abs(round(pooled["values"][lab], 2) - round(per_ep[lab], 2)), 6) for lab in g + p}
    differ = {lab: d for lab, d in printed.items() if d > 1e-9}
    differ_txt = ""
    if differ:
        by_arm = {}
        for lab in differ:
            by_arm.setdefault(lab.rsplit("_s", 1)[0], []).append(lab.rsplit("_s", 1)[1])
        differ_txt = (" Table~\\ref{tab:supp_seeds_main}: per-episode means (they differ by "
                      f"{'' if len(set(differ.values())) == 1 else 'at most '}{num(max(differ.values()), 2)} for "
                      + "; ".join(f"{tex_name(a)} agent{'s' if len(k) > 1 else ''} {' and '.join(k)}"
                                  for a, k in by_arm.items())
                      + ("; same ranks and $p$)." if abs(ep["p"] - pooled["p"]) < 1e-12 else ")."))
    body = [r"Measure & Arm & " + " & ".join(f"Agent {k}" for k in range(1, 6)) + r" & Median & $p$ \\", r"\midrule"]
    for key, title, fmt in measures:
        m = t["tests"][key]
        for i, (arm, labels, med) in enumerate((("G", g, m["median_G"]), ("P", p, m["median_P"]))):
            cells = [fmt(m["values"][lab]) for lab in labels]
            first = title if i == 0 else ""
            pv = pval(m["p"]) if i == 0 else ""
            body.append(f"{first} & {tex_name(arm)} & " + " & ".join(cells) + f" & {fmt(med)} & {pv} \\\\")
        if key != measures[-1][0]:
            body.append(r"\addlinespace")
    note = f"Share free: pooled over the Set A group-epochs.{differ_txt} Ties take mid-ranks; ``never'' ranks last."
    write_table("tab_S11_curve_tests_r1",
                "Seed-level tests of Guided PPO against Pure PPO: share designated free, and steps needed to cost "
                "less than all free on the validation set.".replace("PPO", r"\ac{PPO}"),
                "tab:supp_curve_tests", "\n".join(body), "llrrrrrrr", note=note, tabcolsep="4pt")


def main():
    assert tuple(tex_name(k) for k in ("G10_teacher", "GH")) == tuple(
        tex_name(f"Guided PPO (H = {h} teacher)", is_key=False) for h in (10, 30))   # the two teacher names
    seeds = pd.read_csv(SUMMARY_DIR / "setA_seeds.csv")
    new = pd.read_csv(SUMMARY_DIR / "r2p_setA_seeds.csv")   # the stored rows plus the trust-gated agents
    is_tg = new["row"] == "TGI30"
    pd.testing.assert_frame_equal(new[~is_tg].reset_index(drop=True), seeds, check_exact=False, rtol=1e-12)
    seeds = pd.concat([seeds, new[is_tg]], ignore_index=True)
    assert seeds["seen_before_plan"].all()
    selected = load_json(SUMMARY_DIR / "curve_steps.json")["selected"]
    af = all_free_means()
    seed_table(seeds, MAIN_ARMS, selected, af, "tab_S11_seeds_main_r1", "tab:supp_seeds_main",
               "Results of each agent on Set A for the arms trained for 150,000 steps, at the checkpoint chosen on "
               "the validation set.")
    p100 = load_json(SUMMARY_DIR / "descriptive_items.json")["items"]["at_100k_steps_vs_pure_ppo"]["labels"]["P100"]
    kept = [lab for lab in p100 if lab.startswith("P_s")]
    assert set(p100) - set(kept) == set(seeds[seeds["row"] == "P100"]["label"])
    kept_k = sorted(int(lab.rsplit("_s", 1)[1]) for lab in kept)
    capped_k = sorted(lab.rsplit("_s", 1)[1] for lab in set(p100) - set(kept))   # the agent trained with the cap
    assert len(capped_k) == 1
    g100_steps = {checkpoint_step(lab) for lab in seeds[seeds["row"] == "G100"]["label"]}
    assert len(g100_steps) == 1 and not any(lab.startswith("G100") for lab in selected)
    seed_table(seeds, VARIANT_ARMS, selected, af, "tab_S11_seeds_variants_r1", "tab:supp_seeds_variants",
               "Results of each agent on Set A for the design, setting and encoder comparisons at 100,000 steps, "
               "against Guided PPO at 100,000 steps.".replace("PPO", r"\ac{PPO}"),
               extra_note=(f"Pure \\ac{{PPO}}, 100,000-step cap: agents {kept_k[0]}--{kept_k[-1]} at their checkpoints in "
                           f"Table~\\ref{{tab:supp_seeds_main}} (at most "
                           f"{num(max(selected[lab]['step'] for lab in kept))} steps); agent {capped_k[0]}, listed "
                           f"here, chosen on V under the cap."))
    curve_test_table(seeds)


if __name__ == "__main__":
    main()
