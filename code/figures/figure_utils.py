"""
Shared helpers for the Section 9 figure scripts.

Provides:
- Paths to evaluation results and the manuscript figure directory.
- Display-name maps so that internal policy keys turn into manuscript labels.
- The H=20 exclusion rule and the canonical policy order.
- ``load_results()`` / ``load_problem_set()`` shortcuts.
- ``policy_episode_df()`` that flattens results into a tidy DataFrame.
- ``setup_mpl()`` that configures matplotlib for manuscript-quality output.
"""

import sys
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

REPO = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = REPO / "outputs" / "eval" / "full_run"
PROBLEM_SETS_DIR = REPO / "outputs" / "eval" / "problem_sets"
PAPER_FIG_DIR = REPO / "exhibits" / "figures"
PAPER_DATA_DIR = PAPER_FIG_DIR / "data"
PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
PAPER_DATA_DIR.mkdir(parents=True, exist_ok=True)

# Policies excluded from every analysis.
EXCLUDED = {"network_heuristic_H20"}

# Display names for the manuscript.
DISPLAY_NAMES = {
    "all_free":                  "All free",
    "all_paid":                  "All paid",
    "half_free":                 "Half free",
    "random":                    "Random",
    "high_risk_free_50":         "High-risk free",
    "price_sensitive_free_50":   "Price-sensitive free",
    "largest_groups_free_50":    "Largest-susceptible free",
    "most_infected_free_50":     "Most-infected free",
    "composite_score_50":        "Composite score",
    "network_heuristic_H10":     "Network heuristic",
    "trained_checkpoint_200064": "Pure PPO",
    "trained_checkpoint_100352": "Guided PPO",
}

# Canonical row order from naive to model-based to learned.
POLICY_ORDER = [
    "all_free", "all_paid", "half_free", "random",
    "high_risk_free_50", "most_infected_free_50",
    "price_sensitive_free_50", "largest_groups_free_50", "composite_score_50",
    "network_heuristic_H10",
    "trained_checkpoint_200064",
    "trained_checkpoint_100352",
]

# Color map for line/bar plots. Naive baselines use sequential grays;
# state-aware static rules use a qualitative palette (ColorBrewer Dark2,
# colorblind-safe); the headline trio uses Okabe-Ito accents so the teacher,
# the ablation control, and the headline policy are unambiguous.
POLICY_COLORS = {
    "all_free":                  "#525252",
    "all_paid":                  "#737373",
    "half_free":                 "#969696",
    "random":                    "#BDBDBD",
    "high_risk_free_50":         "#1B9E77",
    "most_infected_free_50":     "#7570B3",
    "price_sensitive_free_50":   "#E7298A",
    "largest_groups_free_50":    "#66A61E",
    "composite_score_50":        "#A6761D",
    "network_heuristic_H10":     "#D55E00",   # vermillion -- teacher
    "trained_checkpoint_200064": "#000000",   # black -- pure PPO (ablation)
    "trained_checkpoint_100352": "#0072B2",   # blue -- guided PPO (headline)
}

# Set-to-file mapping.
SET_NAMES = [
    "set_A_main",
    "set_B_stable", "set_B_borderline", "set_B_unstable",
    "set_C_threshold_grid",
    "set_D_topology_grid",
    "set_E_scale_N300", "set_E_scale_N500",
    "set_E_scale_N1000", "set_E_scale_N2000",
]


def load_results(set_name):
    path = RESULTS_DIR / set_name / "results.pkl"
    with open(path, "rb") as f:
        return pickle.load(f)


def load_problem_set(set_name):
    path = PROBLEM_SETS_DIR / f"{set_name}.pkl"
    with open(path, "rb") as f:
        return pickle.load(f)


def display(policy_key):
    return DISPLAY_NAMES.get(policy_key, policy_key)


def policy_episode_df(results, exclude=EXCLUDED):
    """Tidy episode-level DataFrame, dropping policies in ``exclude``."""
    rows = []
    for (pname, prob_id), eval_result in results.results.items():
        if pname in exclude:
            continue
        for ep_idx, ep in enumerate(eval_result.episodes):
            rows.append({
                "policy": pname,
                "problem_id": prob_id,
                "episode": ep_idx,
                "total_cost": ep.total_cost,
                "illness_cost": ep.illness_cost,
                "free_vax_cost": ep.free_vax_cost,
                "paid_vax_revenue": ep.paid_vax_revenue,
                "total_infections": ep.total_infections,
                "total_vaccinations_free": ep.total_vaccinations_free,
                "total_vaccinations_paid": ep.total_vaccinations_paid,
                "peak_infected_frac": ep.peak_infected_frac,
                "final_vaccinated_frac": ep.final_vaccinated_frac,
                "final_infected_frac": ep.final_infected_frac,
                "episode_length": ep.episode_length,
            })
    return pd.DataFrame(rows)


def problem_mean_cost_df(results, exclude=EXCLUDED):
    """One row per (policy, problem) — mean cost across episodes."""
    df = policy_episode_df(results, exclude=exclude)
    agg = df.groupby(["policy", "problem_id"]).agg(
        mean_cost=("total_cost", "mean"),
        std_cost=("total_cost", "std"),
        n_episodes=("total_cost", "size"),
    ).reset_index()
    return agg


def bootstrap_ci(values, n_boot=10000, alpha=0.05, rng=None):
    """Percentile bootstrap CI for the mean."""
    if rng is None:
        rng = np.random.default_rng(20260524)
    arr = np.asarray(values)
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boot_means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(arr.mean()), float(lo), float(hi)


def policy_action_history(results, exclude=EXCLUDED):
    """Yield (policy, problem_id, episode_idx, actions_array) for stored episodes.

    ``actions_array`` is a 2-D numpy array of shape [n_steps, K].
    Skips episodes whose ``actions`` attribute is None.
    """
    for (pname, prob_id), eval_result in results.results.items():
        if pname in exclude:
            continue
        for ep_idx, ep in enumerate(eval_result.episodes):
            if ep.actions is None:
                continue
            actions = np.stack(ep.actions, axis=0)  # [n_steps, K]
            yield pname, prob_id, ep_idx, actions


def setup_mpl():
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    mpl.rcParams["text.usetex"] = True
    mpl.rcParams["text.latex.preamble"] = r"\usepackage{amsmath}"
    mpl.rcParams["font.family"] = "serif"
    # Sizes and weights are for a figure drawn at its printed width.
    mpl.rcParams["font.size"] = 9
    mpl.rcParams["axes.titlesize"] = 9
    mpl.rcParams["axes.labelsize"] = 9
    mpl.rcParams["xtick.labelsize"] = 8
    mpl.rcParams["ytick.labelsize"] = 8
    mpl.rcParams["legend.fontsize"] = 8
    mpl.rcParams["axes.linewidth"] = 0.6
    mpl.rcParams["xtick.major.width"] = 0.6
    mpl.rcParams["ytick.major.width"] = 0.6
    mpl.rcParams["xtick.major.size"] = 3
    mpl.rcParams["ytick.major.size"] = 3
    mpl.rcParams["grid.linewidth"] = 0.4
    mpl.rcParams["lines.linewidth"] = 1.2
    mpl.rcParams["lines.markersize"] = 4
    mpl.rcParams["patch.linewidth"] = 0.5
    mpl.rcParams["errorbar.capsize"] = 2
    mpl.rcParams["figure.dpi"] = 120
    mpl.rcParams["savefig.bbox"] = "tight"
    mpl.rcParams["savefig.pad_inches"] = 0.03
    mpl.rcParams["figure.constrained_layout.use"] = True
    mpl.rcParams["figure.constrained_layout.h_pad"] = 0.05
    mpl.rcParams["figure.constrained_layout.w_pad"] = 0.08
    mpl.rcParams["figure.constrained_layout.hspace"] = 0.06
    mpl.rcParams["figure.constrained_layout.wspace"] = 0.08
    return plt


def save_data(df, name):
    """Write the figure's underlying data to ``exhibits/figures/data/<name>.csv``."""
    out = PAPER_DATA_DIR / f"{name}.csv"
    df.to_csv(out, index=False)
    print(f"  data: {out.relative_to(REPO)}")


def save_fig(fig, name):
    """Write the figure as ``exhibits/figures/<name>.pdf``."""
    out = PAPER_FIG_DIR / f"{name}.pdf"
    fig.savefig(out)
    print(f"  fig : {out.relative_to(REPO)}")


def reconstruct_breakthroughs(ep_df, results):
    """Add a ``breakthroughs`` column (V->I events) to an episode DataFrame.

    The environment charges illness cost on S->I plus V->I events but stores only the
    S->I count, so the V->I count is recovered exactly as
    illness_cost / C_illness - total_infections (illness_cost / C_illness is an integer).
    """
    specs = results.problem_specs.set_index("problem_id")
    c_i = ep_df.problem_id.map(specs["C_illness"])
    events = (ep_df.illness_cost / c_i).round()
    ep_df = ep_df.copy()
    ep_df["infection_events"] = events
    ep_df["breakthroughs"] = events - ep_df.total_infections
    return ep_df


# ---------------------------------------------------------------- revision 1 (appended 2026-12-10)
# For the revision-1 exhibits. The definitions
# above keep the keys of the submitted results (outputs/eval/full_run) and do not change.
# The revision part files name a fixed policy by its registered name (network_heuristic is the
# H = 10 heuristic) and a trained seed as <arm>_s<k>; revision1.analysis.arm_of gives the arm.
# The maps below are keyed by fixed-policy names and by arms.

import functools  # noqa: E402

from revision1.settings import EVAL_DIR as REV_EVAL_DIR, SETS_DIR as REV_SETS_DIR  # noqa: E402

# Revision labels of policies that already have a display name and a color above (same values)
_SAME_AS = {
    "network_heuristic": "network_heuristic_H10",
    "high_risk_free": "high_risk_free_50",
    "price_sensitive_free": "price_sensitive_free_50",
    "largest_groups_free": "largest_groups_free_50",
    "most_infected_free": "most_infected_free_50",
    "composite_score": "composite_score_50",
    "G": "trained_checkpoint_100352", "GN": "trained_checkpoint_100352", "G10": "trained_checkpoint_100352",
    "P": "trained_checkpoint_200064", "PN": "trained_checkpoint_200064", "P10": "trained_checkpoint_200064",
}
for _new, _old in _SAME_AS.items():
    DISPLAY_NAMES[_new] = DISPLAY_NAMES[_old]
    POLICY_COLORS[_new] = POLICY_COLORS[_old]

# New arms and rules
DISPLAY_NAMES.update({
    "TGI30": "Trust-gated PPO",                       # trust-gated agents, H = 30 teacher
    "network_heuristic_H30": "Network heuristic (H = 30)",
    "GH": "Guided PPO (H = 30 teacher)",              # decaying-weight design, H = 30 teacher
    "SH150": "Potential-guided PPO",
    "PRIOR150": "No-teacher control",
    "PENT05": "Tuned pure PPO",
    "threshold_rule_paid": "Threshold rule (paid fallback)",
    "threshold_rule_free": "Threshold rule (free fallback)",
    "network_heuristic_H1_sub10": "Myopic rule",
    "oracle_const": "Best constant vector",           # per instance, chosen on separate selection episodes
    "G_published": "Submitted agent",                 # the submitted guided checkpoint
})

# Learners take Okabe-Ito hues; fixed rules take grays (their marker and line style tell them apart)
POLICY_COLORS.update({
    "TGI30": "#009E73",                       # Okabe-Ito bluish green
    "network_heuristic_H30": "#4D4D4D",       # dark gray; vermillion stays with H = 10
    "GH": "#56B4E9",                          # Okabe-Ito sky blue
    "SH150": "#CC79A7",                       # Okabe-Ito reddish purple
    "PRIOR150": "#E69F00",                    # Okabe-Ito orange
    "PENT05": "#666666",                      # Dark2 gray, next to the black of pure PPO
    "threshold_rule_paid": "#333333",
    "threshold_rule_free": "#8C8C8C",
    "network_heuristic_H1_sub10": "#A6A6A6",
    "oracle_const": "#808080",
    "G_published": "#B3B3B3",
})

# Marker and line style, so that every series stays distinct in grayscale. Each
# entity has its own marker. Trust-gated PPO and the H = 30 heuristic have their own styles; Guided PPO and
# Pure PPO keep the styles of the submitted scale-generalization figure.
_GUIDED, _PURE = ("o", "-"), ("x", (0, (5, 1, 1, 1)))
_STYLES = {
    "G": _GUIDED, "GN": _GUIDED, "G10": _GUIDED,
    "P": _PURE, "PN": _PURE, "P10": _PURE,
    "network_heuristic": ("v", "--"),
    "TGI30": ("D", "-"),
    "network_heuristic_H30": ("s", "-."),
    "GH": ("^", (0, (5, 5))),
    "SH150": ("P", (0, (3, 1, 1, 1, 1, 1))),
    "PRIOR150": ("X", ":"),
    "PENT05": ("+", (0, (8, 2))),
    "threshold_rule_paid": (">", (0, (5, 2, 1, 2, 1, 2))),
    "threshold_rule_free": ("h", (0, (10, 3))),
    "network_heuristic_H1_sub10": ("<", (0, (2, 2))),
    "oracle_const": ("p", (0, (1, 1))),
    "G_published": ("*", (0, (1, 3))),
}
POLICY_MARKERS = {k: m for k, (m, _) in _STYLES.items()}
POLICY_LINESTYLES = {k: ls for k, (_, ls) in _STYLES.items()}

# Names that the A2 pass left open: the exploratory trust-gated agents with
# the H = 10 teacher, the case-study comparison policy and oracles, the submitted pure-PPO agent, and
# the shorter heuristic horizons of the supplement tables. Same rules as above.
_MORE = {
    # label: (display name, color, marker, line style)
    "TGI10x": ("Trust-gated PPO (H = 10 teacher)", "#66C2A5", "1", (0, (4, 2))),   # exploratory only
    "age_tiered": ("Age-tiered subsidy rule", "#882255", "8", (0, (6, 2, 2, 2))),
    "P_published": ("Submitted pure PPO agent", "#C7C7C7", "4", (0, (1, 4))),
    "deployable_const": ("Deployable constant vector", "#999999", "3", (0, (2, 4))),
    "oracle_pop": ("Best constant vector (population-average costs)", "#808080", "p", (0, (1, 1))),
    "oracle_age": ("Best constant vector (age-specific costs)", "#9E9E9E", "H", (0, (1, 2))),
    "network_heuristic_H2": ("Network heuristic (H = 2)", "#C4C4C4", "2", (0, (3, 3))),
    "network_heuristic_H5": ("Network heuristic (H = 5)", "#8F8F8F", "|", (0, (6, 3))),
}
for _k, (_name, _color, _marker, _ls) in _MORE.items():
    DISPLAY_NAMES[_k] = _name
    POLICY_COLORS[_k] = _color
    POLICY_MARKERS[_k] = _marker
    POLICY_LINESTYLES[_k] = _ls

# Set A was opened before the analysis plan: its test rows are
# labeled 'data seen before the analysis plan' in every exhibit
SEEN_BEFORE_PLAN = {("set_A_main", "test")}


def _pilot(label):
    """Runs of the short pilot on V that chose the pull weight (PIL*, ppo_PIL*) are not read."""
    return label.removeprefix("ppo_").startswith("PIL")


@functools.lru_cache(maxsize=None)
def rev_instances(set_name):
    """Instance IDs (problem-set order) and c_V (Problem.C_free_vax) per instance of a revision set.

    The pickle is RUN/problem_sets/bench/<set>.pkl (Sets A-E) or RUN/problem_sets/<set>.pkl
    (the other sets), searched in that order, as revision1.evaluate_sets.load_set does.
    """
    for folder in (REV_SETS_DIR / "bench", REV_SETS_DIR):
        path = folder / f"{set_name}.pkl"
        if path.exists():
            with open(path, "rb") as f:
                problems = pickle.load(f).problems
            ids = tuple(p.problem_id for p in problems)
            assert len(set(ids)) == len(ids), f"instance IDs repeat within {set_name}"
            return ids, {p.problem_id: float(p.C_free_vax) for p in problems}
    raise FileNotFoundError(f"problem set {set_name} not found under {REV_SETS_DIR}")


def load_parts(set_name, labels=None, block="test", complete=True):
    """Tidy episode table of the revision part files RUN/eval/sets/<set>/<block>/<label>/<instance>.csv.

    Columns: set, block, the part-file columns (label, instance, episode, episode_seed, total_cost,
    illness_cost, free_vax_cost, paid_vax_revenue, total_infections, vax_free, vax_paid, ..., actions;
    shadow_actions for shadow runs), then c_v (the instance's C_free_vax), net_cost (the planner's net
    cost, equal to total_cost), provision_cost (net cost plus c_v per paid dose) and seen_before_plan.
    ``actions`` stays a string ("11001;00110;..."), so leading zeros survive.

    labels: a list of labels, or None for every label folder of the block. A pilot label (PIL*) raises
    ValueError; with labels=None the pilot folders are skipped unread. complete: raise unless every
    label has a part file for every instance of the set. Rows are sorted by label, then problem-set
    order, then episode.
    """
    base = REV_EVAL_DIR / "sets" / set_name / block
    if labels is None:
        labels = sorted(d.name for d in base.iterdir() if d.is_dir() and not _pilot(d.name)) if base.is_dir() else []
    else:
        labels = [labels] if isinstance(labels, str) else list(labels)
        refused = [lab for lab in labels if _pilot(lab)]
        if refused:
            raise ValueError(f"refused: pilot runs are not read: {refused}")
    if not labels:
        raise FileNotFoundError(f"no part files under {base}")
    ids, c_v = rev_instances(set_name)
    frames, errors = [], []
    for label in labels:
        files = sorted((base / label).glob("*.csv"))
        stems = {f.stem for f in files}
        if stems - set(ids):
            errors.append(f"{label}: {len(stems - set(ids))} files of instances outside {set_name}")
        if complete and set(ids) - stems:
            errors.append(f"{label}: {len(set(ids) - stems)} of {len(ids)} instances missing")
        for f in files:
            part = pd.read_csv(f, dtype={"label": str, "instance": str, "actions": str, "shadow_actions": str})
            if not ((part["label"] == label).all() and (part["instance"] == f.stem).all()):
                errors.append(f"{label}: {f.name} holds rows of another label or instance")
            frames.append(part)
    if errors:
        raise ValueError(f"part files of {set_name}/{block} not usable:\n  " + "\n  ".join(errors))
    if not frames:
        raise FileNotFoundError(f"no part files of {labels} under {base}")
    df = pd.concat(frames, ignore_index=True)
    df["actions"] = df["actions"].fillna("")
    df.insert(0, "block", block)
    df.insert(0, "set", set_name)
    df["c_v"] = df["instance"].map(c_v)
    df["net_cost"] = df["total_cost"]
    df["provision_cost"] = df["total_cost"] + df["c_v"] * df["vax_paid"]
    df["seen_before_plan"] = (set_name, block) in SEEN_BEFORE_PLAN
    order = {inst: i for i, inst in enumerate(ids)}
    df["_order"] = df["instance"].map(order)
    df = df.sort_values(["label", "_order", "episode"], kind="stable").drop(columns="_order")
    return df.reset_index(drop=True)

# ---------------------------------------------------------------- names of the supplement arms (2026-12-10)
# Display names of the ablation, setting, encoder and other pure-PPO arms for the supplement exhibits of
# Sections S11-S14. Each name is
# taken from the run table of the supplement (Table S9.2, tab:supp_runs) or from the text of amendments (h)
# and (i). No colors: a figure that shows one of these arms alone draws it in the color of its family
# (POLICY_COLORS["G"] for variants of the guided agent, POLICY_COLORS["P"] for variants of pure PPO).
DISPLAY_NAMES.update({
    "G100": "Guided PPO, 100,000 steps",            # the guided seeds' checkpoint at 100,352 steps
    "P100": "Pure PPO, 100,000-step cap",           # pure-PPO checkpoints chosen on V with the 100k cap
    "PRIOR": "Fixed prior",
    "NOISY": "Teacher with label errors",
    "KLc": "Constant weight",
    "KICK": "Kickstarting form",
    "BCT": "Behavior cloning, then PPO",
    "DAG": "Imitation only",
    "SHAPE": "Shaping",
    "LAM03": r"Initial weight $\lambda_0=0.3$",
    "LAM3": r"Initial weight $\lambda_0=3$",
    "ANN30": "End of the decay at 30,000 steps",
    "ANN80": "End of the decay at 80,000 steps",
    "TEMP05": r"Temperature $\omega=0.5$",
    "TEMP2": r"Temperature $\omega=2$",
    "PLR3": r"Pure PPO, learning rate $3\times10^{-4}$",
    "PEP4": "Pure PPO, fewer, larger updates",
    "MLP": "No edges",
    "MLPDEG": "No edges, node degree",
    "GAT": "Graph attention",
    "PMLP": "Pure PPO, no edges",
    "T21a": "Pure PPO, provision-cost reward",
})
# The exact optimal policy of the small instances (supplement Section S1.6 and Table S12.1).
DISPLAY_NAMES["exact_optimal"] = "Exact optimal policy"

# The two constant baselines are usually drawn as reference lines: line style only, no marker.
POLICY_MARKERS.update({"all_free": "", "all_paid": ""})
POLICY_LINESTYLES.update({"all_free": (0, (4, 2)), "all_paid": (0, (1, 1))})

# ---------------------------------------------------------------- names of Sections S15-S17 (2026-12-11)
# Names and one line style for the supplement exhibits of Sections S15-S17. This module is
# the single source of display names. The keys below are display keys, not run labels: an exhibit uses one
# where it must name the teacher, or the mean field, of an arm that has a plain name elsewhere.
DISPLAY_NAMES.update({
    "G10_teacher": "Guided PPO (H = 10 teacher)",       # the ten guided agents, next to "Guided PPO (H = 30 teacher)"
    "TGI30_teacher": "Trust-gated PPO (H = 30 teacher)",  # in exhibits that also show the exploratory agents
    "TGI10x_exploratory": "Trust-gated PPO (H = 10 teacher, exploratory)",
    "network_heuristic_base_mf": "Network heuristic (H = 10, base mean field)",  # under a model variant
})
for _v in ("sirv", "btv", "cap05", "cap10"):  # the H = 10 heuristic whose mean field has the variant's flows
    DISPLAY_NAMES[f"network_heuristic_{_v}"] = "Network heuristic (H = 10, matching mean field)"
# The exploratory agents had the dash pattern (4, 2) of the all-free line; no other entity uses this one.
POLICY_LINESTYLES["TGI10x"] = (0, (8, 2, 2, 2, 2, 2))

# ---------------------------------------------------------------- one name for the guided agents (2026-12-11)
# One name for the ten guided agents with the H = 10 teacher in every exhibit. This
# line replaces the value above.
DISPLAY_NAMES["G10_teacher"] = "Guided PPO (H = 10)"

# ---------------------------------------------------------------- shared style additions (2026-12-11)
# Nothing above changes.
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# The two muted accents of the shared style, for series that are not policies; the fill of a
# tolerance band (such as the +-2% margin); and the diverging scale blue, light gray, ochre.
ACCENT_BLUE, ACCENT_OCHRE = "#2A649A", "#C07A2C"
MARGIN_GRAY = "0.92"
DIVERGING_CMAP = LinearSegmentedColormap.from_list("blue_gray_ochre", [ACCENT_BLUE, "#F2F2F2", ACCENT_OCHRE])

# All free is dotted, as in main Figure 4 and the S11 and S17 figures; its earlier dash (4, 2) looked
# like the dashed H = 10 heuristic in grayscale. All paid leaves the dotted (1, 1), which is now too close to all free.
POLICY_LINESTYLES.update({"all_free": (0, (1, 1.5)), "all_paid": (0, (1, 1, 1, 1, 1, 4))})


# No creation date in the PDF, so that a rerun writes the same bytes. Replaces save_fig above.
def save_fig(fig, name):
    """Write the figure as ``exhibits/figures/<name>.pdf`` (no time stamp: a rerun gives the same file)."""
    out = PAPER_FIG_DIR / f"{name}.pdf"
    fig.savefig(out, metadata={"CreationDate": None})
    print(f"  fig : {out.relative_to(REPO)}")


# ---------------------------------------------------------------- the two guided arms (2026-12-11)
# Where one exhibit or sentence
# names both teachers of the decaying-weight design, the two arms are "Guided PPO (H = 10 teacher)" and "Guided PPO
# (H = 30 teacher)" (DISPLAY_NAMES["GH"]); elsewhere the H = 10 arm is plain "Guided PPO" (DISPLAY_NAMES["G"]). The form
# "Guided PPO (H = 10)" is not used, because its parenthesis reads as the agent's own horizon. This line replaces
# the block "one name for the guided agents" above.
DISPLAY_NAMES["G10_teacher"] = "Guided PPO (H = 10 teacher)"
