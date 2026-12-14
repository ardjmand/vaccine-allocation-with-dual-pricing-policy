"""
Main Figure 4: training curves on the validation set V. It draws all ten agents
of Guided PPO and of pure PPO.

    python -B figures/fig_training_curves_r1.py        # run from code/

Reads RUN/eval/summary/curves_per_run.csv, curves_arm.csv and curves_reference.csv,
and the guidance weight from the training logs RUN/train/logs/ppo_{G,GN}_s<k>/training_*.jsonl. Writes
exhibits/figures/training_curves_r1.pdf (drawn at the include width, \\linewidth = 468 pt) and
exhibits/figures/data/training_curves_r1.csv.

(a) Guided PPO (the ten agents G_s1-s5 and GN_s1-s5 of the decaying-weight design, H = 10 teacher), (b) Pure PPO (the
ten agents P_s1-s5 and PN_s1-s5), (c) Trust-gated PPO (the ten agents TGI30_s1-s10, H = 30 teacher): the mean planner's
net cost on V (30 instances x 2 paired episodes) of every saved checkpoint, one thin line per agent, a thick line for the
median over the agents and a light band for their interquartile range (quartiles as numpy.percentile, the method of
curves_arm.csv, which this script reproduces for every arm of five or ten agents); a marker on each agent's checkpoint
chosen on V (its lowest net cost on V), in the arm's marker; horizontal lines at the V costs of all-free and of the
network heuristic with H = 10 and H = 30. The costs of the benchmark have no named unit in the paper, so the axis gives
the scale only.
(d) The guidance weight lambda_t of the decaying-weight design: the value that the training log records with each
update (the ten agents log the same values; the script checks this). The trust-gated agents keep a constant weight, so
they have no curve in (d). The pilot runs are not read.
"""

import json
import re

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from matplotlib.legend_handler import HandlerTuple

import figure_utils as fu
from revision1.settings import TRAIN_DIR

NAME = "training_curves_r1"
SUMMARY = fu.REV_EVAL_DIR / "summary"
LOG_DIR = TRAIN_DIR / "logs"
WIDTH_IN = 468 / 72                     # \linewidth of elsarticle 3p
ARMS = [("G10", ["G", "GN"], 10), ("P10", ["P", "PN"], 10), ("TGI30", ["TGI30"], 10)]   # (method, run arms, agents)
REFS = {  # key in curves_reference.csv: (label key, color, line style)
    "all_free": ("all_free", fu.POLICY_COLORS["all_free"], ":"),
    "network_heuristic": ("network_heuristic", fu.POLICY_COLORS["network_heuristic"],
                          fu.POLICY_LINESTYLES["network_heuristic"]),
    "network_heuristic_H30": ("network_heuristic_H30", fu.POLICY_COLORS["network_heuristic_H30"],
                              fu.POLICY_LINESTYLES["network_heuristic_H30"]),
}


def tex(name):
    """Display name with the horizon in math (H = 30 -> $H = 30$); H = 10 is named when H = 30 is present."""
    if name == fu.DISPLAY_NAMES["network_heuristic"]:
        name += " (H = 10)"
    return re.sub(r"H = (\d+)", r"$H = \1$", name)


def quartiles(sub):
    """Median and quartiles over the agents at each step (numpy.percentile, as revision1.curves_r1)."""
    piv = sub.pivot(index="step", columns="run", values="v_cost_net").sort_index()
    assert piv.notna().all().all(), "agents lack a checkpoint at some step"
    q = np.percentile(piv.values, [25, 50, 75], axis=1)
    return pd.DataFrame(dict(step=piv.index, n_seeds=piv.shape[1], v_cost_net_q25=q[0], v_cost_net_median=q[1],
                             v_cost_net_q75=q[2]))


def guidance_weight():
    """(step, lambda_t) of the ten guided agents from their training logs; they must log identical values."""
    series = []
    for run in [f"{a}_s{k}" for a in ("G", "GN") for k in range(1, 6)]:
        files = sorted((LOG_DIR / f"ppo_{run}").glob("training_*.jsonl"))
        assert len(files) == 1, f"{run}: expected one training log"
        rows = [json.loads(line) for line in files[0].read_text(encoding="utf-8").splitlines() if line.strip()]
        series.append(pd.Series({r["timesteps"]: r["guidance_weight"] for r in rows}, name=run))
    df = pd.concat(series, axis=1)
    assert df.notna().all().all() and (df.max(axis=1) - df.min(axis=1)).max() < 1e-12, "agents differ"
    return df.iloc[:, 0].rename_axis("step").rename("lambda").reset_index()


def first_below(sub, level, col="v_cost_net"):
    """Per agent: the first checkpoint step with a V cost below the level (None if never)."""
    out = {}
    for run, r in sub.groupby("run"):
        r = r.sort_values("step")
        hit = r[r[col] < level - 1e-9]
        out[run] = int(hit.step.iloc[0]) if len(hit) else None
    return out


def main():
    plt = fu.setup_mpl()
    plt.rcParams["savefig.bbox"] = "standard"      # keep the drawn width: the PDF is exactly the include width
    runs = pd.read_csv(SUMMARY / "curves_per_run.csv")
    arm_stored = pd.read_csv(SUMMARY / "curves_arm.csv")
    ref = pd.read_csv(SUMMARY / "curves_reference.csv").set_index("policy")
    lam = guidance_weight()
    for a in ("G", "GN", "P", "PN", "TGI30"):          # the method of the stored medians is reproduced
        mine, st = quartiles(runs[runs.arm == a]), arm_stored[arm_stored.arm == a].sort_values("step")
        for c in ("v_cost_net_q25", "v_cost_net_median", "v_cost_net_q75"):
            assert np.allclose(mine[c].values, st[c].values, rtol=0, atol=1e-6), (a, c)

    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_IN, 4.5), sharex=True)
    data = []
    for ax, (arm, run_arms, n_seeds), letter in zip(axes.flat[:3], ARMS, "abc"):
        sub = runs[runs.arm.isin(run_arms)]
        assert sub.run.nunique() == n_seeds and not sub.exploratory.any()
        assert (sub.groupby("run").selected.sum() == 1).all(), f"{arm}: one chosen checkpoint per agent expected"
        color, marker = fu.POLICY_COLORS[arm], fu.POLICY_MARKERS[arm]
        for key, (_, rc, rls) in REFS.items():
            ax.axhline(ref.loc[key, "v_cost_net"] / 1000, color=rc, linestyle=rls, linewidth=1.0, zorder=1)
        for run, r in sub.groupby("run"):
            r = r.sort_values("step")
            ax.plot(r.step / 1000, r.v_cost_net / 1000, color=color, linewidth=0.6, alpha=0.55, zorder=2)
            sel = r[r.selected]
            ax.plot(sel.step / 1000, sel.v_cost_net / 1000, linestyle="none", marker=marker, markersize=4,
                    color=color, markeredgecolor="black" if marker not in "x+" else color, markeredgewidth=0.4,
                    zorder=4)
            data.append(r[["run", "step", "v_cost_net", "selected"]].assign(arm=arm, panel=letter, series="agent"))
        med = quartiles(sub)
        assert (med.n_seeds == n_seeds).all()
        ax.fill_between(med.step / 1000, med.v_cost_net_q25 / 1000, med.v_cost_net_q75 / 1000, color=color,
                        alpha=0.2, linewidth=0, zorder=1.5)
        ax.plot(med.step / 1000, med.v_cost_net_median / 1000, color=color, linewidth=1.7, zorder=3)
        data.append(pd.DataFrame(dict(arm=arm, run="median", step=med.step, v_cost_net=med.v_cost_net_median,
                                      v_cost_net_q25=med.v_cost_net_q25, v_cost_net_q75=med.v_cost_net_q75,
                                      panel=letter, series="median and interquartile range over agents")))
        ax.set_title(f"({letter}) {fu.DISPLAY_NAMES[arm]}")
        ax.set_ylim(9.4, 14.6)
        ax.set_yticks([10, 11, 12, 13, 14])
        if letter in "ac":
            ax.set_ylabel("Planner's net cost on V\n(mean per episode, thousands)")
        else:
            ax.tick_params(labelleft=False)
    ax = axes[1, 1]
    ax.plot(lam.step / 1000, lam["lambda"], color=fu.POLICY_COLORS["G10"], linewidth=1.2)
    ax.set_title(f"(d) {fu.DISPLAY_NAMES['G10']}: guidance weight")
    ax.set_ylabel(r"Guidance weight $\lambda_t$")
    ax.set_ylim(-0.03, 1.05)
    data.append(pd.DataFrame(dict(arm="G10", run="all ten agents", step=lam.step, guidance_weight=lam["lambda"],
                                  panel="d", series="guidance weight")))
    for a in axes[1]:
        a.set_xlabel("Environment steps (thousands)")
    for a in axes.flat:
        a.set_xlim(0, 155)
        a.set_xticks([0, 25, 50, 75, 100, 125, 150])
        a.grid(False)

    gray = "#4D4D4D"
    chosen = tuple(mlines.Line2D([], [], color=fu.POLICY_COLORS[arm], linestyle="none", marker=m, markersize=4,
                                 markeredgecolor="black" if m not in "x+" else fu.POLICY_COLORS[arm],
                                 markeredgewidth=0.4) for arm, m in ((a, fu.POLICY_MARKERS[a]) for a, _, _ in ARMS))
    middle = (mpatches.Patch(color=gray, alpha=0.2, linewidth=0), mlines.Line2D([], [], color=gray, linewidth=1.7))
    handles = [mlines.Line2D([], [], color=gray, linewidth=0.6, alpha=0.7), middle, chosen]
    labels = ["One agent", "Median and interquartile range over agents", "Checkpoint chosen on V"]
    for key, (lab, rc, rls) in REFS.items():
        handles.append(mlines.Line2D([], [], color=rc, linestyle=rls, linewidth=1.0))
        labels.append(tex(fu.DISPLAY_NAMES[lab]) + " on V")
    fig.legend(handles, labels, loc="outside upper center", ncol=3, frameon=False, columnspacing=1.1,
               handlelength=2.6, handletextpad=0.5,
               handler_map={middle: HandlerTuple(ndivide=1), chosen: HandlerTuple(ndivide=None, pad=0.6)})
    fu.save_fig(fig, NAME)

    refs = pd.DataFrame([dict(panel="a-c", series="reference", run=k, v_cost_net=ref.loc[k, "v_cost_net"])
                         for k in REFS])
    out = pd.concat(data + [refs], ignore_index=True)[["panel", "series", "arm", "run", "step", "v_cost_net",
                                                       "v_cost_net_q25", "v_cost_net_q75", "selected",
                                                       "guidance_weight"]]
    fu.save_data(out, NAME)

    # Numbers for the text and the manifest (descriptive step ranges of Section 7.3, decision D4)
    print("V references (net):", {k: round(ref.loc[k, "v_cost_net"], 2) for k in REFS})
    for arm, run_arms, _ in ARMS:
        sub = runs[runs.arm.isin(run_arms)]
        sel = sub[sub.selected].sort_values("run")
        print(arm, "chosen steps:", dict(zip(sel.run, sel.step)))
        for col, view in (("v_cost_net", "net"), ("v_cost_prov", "prov")):
            for key in ("all_free", "network_heuristic"):
                level = ref.loc[key, f"v_cost_{view}"]
                fb = first_below(sub, level, col)
                hits = [s for s in fb.values() if s is not None]
                print(f"  {view}: first below {key} on V: {min(hits) if hits else None} to "
                      f"{max(hits) if hits else None}; never: {sorted(k for k, s in fb.items() if s is None)}")
    nz = lam[lam["lambda"] > 0]
    print("last logged update with lambda > 0:", int(nz.step.max()), round(float(nz["lambda"].iloc[-1]), 4),
          "; first with lambda = 0:", int(lam[lam["lambda"] == 0].step.min()))


if __name__ == "__main__":
    main()
