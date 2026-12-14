"""
Main Figure 7 of revision 1: coverage by age group on the calibrated influenza instance, simulated against
CDC.

    python -B figures/fig_case_coverage_r1.py        # run from code/

Reads RUN/eval/case/163f9d/report/full/case_coverage.csv (revision1.case_analysis report: daily mean share
vaccinated at least once over the 50 coverage episodes at the fitted uptake rate, with the 95% t-interval of
the mean; and the CDC end-of-month estimates with their 95% intervals). Writes exhibits/figures/case_coverage_r1.pdf
(2 x 3 panels, legend in the sixth cell; drawn at \\linewidth = 468 pt) and exhibits/figures/data/case_coverage_r1.csv.

Series: the age-tiered subsidy rule (simulated mean, light band = 95% interval of the mean); all-free in
panels (c) and (d) only (the reading in which adults are free; same coverage runs; its own light band; the
line style of figure_utils.POLICY_LINESTYLES since G6F1); CDC points: end of
September (input, open circle), end of October (calibration, filled square), end of November (validation,
filled triangle). Hairline at day 31 (end of October), thin dashed light-gray line at day 50.
"""

import json

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import pandas as pd
from matplotlib.legend_handler import HandlerTuple

import figure_utils as fu

NAME = "case_coverage_r1"
CALIB = "163f9d"
REPORT = fu.REV_EVAL_DIR / "case" / CALIB / "report" / "full"
WIDTH_IN = 468 / 72                     # \linewidth of elsarticle 3p
GROUPS = ["0-4", "5-17", "18-49", "50-64", "65+"]
TITLES = ["(a) Ages 0--4", "(b) Ages 5--17", "(c) Ages 18--49", "(d) Ages 50--64", "(e) Ages 65 and over"]
ADULTS = ["18-49", "50-64"]
CDC = {  # role in the case_coverage.csv 'policy' column: (legend text, marker, filled)
    "input": ("CDC, end of September (input)", "o", False),
    "calibration": ("CDC, end of October (calibration)", "s", True),
    "validation": ("CDC, end of November (validation)", "^", True),
}
INK = "#000000"
RULE_GRAY = "#8C8C8C"
BAND_ALPHA = 0.22
HORIZON_LINE = dict(color="#A6A6A6", linewidth=0.6, linestyle=(0, (6, 4)))   # day 50: thin, dashed


def main():
    plt = fu.setup_mpl()
    plt.rcParams["savefig.bbox"] = "standard"      # keep the drawn width: the PDF is exactly the include width
    rep = json.loads((REPORT / "report.json").read_text(encoding="utf-8"))
    assert rep["calib_hash"] == CALIB and rep["instance_hash"] == "4c1411d81a01"
    cov = pd.read_csv(REPORT / "case_coverage.csv")
    sim = cov[cov.source == "simulated"]
    obs = cov[cov.source == "CDC"]
    assert set(sim.policy) == {"age_tiered", "all_free"} and set(obs.policy) == set(CDC)
    assert all(len(sim[(sim.policy == p) & (sim.group == g)]) == 62 for p in ("age_tiered", "all_free") for g in GROUPS)
    assert sorted(obs.day.unique()) == [0, 31, 61]

    c_rule, ls_rule = fu.POLICY_COLORS["age_tiered"], fu.POLICY_LINESTYLES["age_tiered"]
    c_af, ls_af = fu.POLICY_COLORS["all_free"], fu.POLICY_LINESTYLES["all_free"]
    rows = []
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH_IN, 3.9), sharey=True)
    for ax, g, title in zip(axes.flat, GROUPS, TITLES):
        series = [("age_tiered", c_rule, ls_rule)] + ([("all_free", c_af, ls_af)] if g in ADULTS else [])
        for pol, color, ls in series:
            s = sim[(sim.policy == pol) & (sim.group == g)].sort_values("day")
            ax.fill_between(s.day, s.lo, s.hi, color=color, alpha=BAND_ALPHA, linewidth=0, zorder=1)
            ax.plot(s.day, s.value, color=color, linestyle=ls, linewidth=1.2, zorder=2)
            rows += [dict(panel=g, series=f"simulated, {pol}", day=int(d), value=v, lo=lo, hi=hi)
                     for d, v, lo, hi in zip(s.day, s.value, s.lo, s.hi)]
        for role, (_, marker, filled) in CDC.items():
            o = obs[(obs.policy == role) & (obs.group == g)].iloc[0]
            ax.errorbar(o.day, o.value, yerr=[[o.value - o.lo], [o.hi - o.value]], fmt=marker, color=INK,
                        markersize=4.5, markerfacecolor=INK if filled else "white", markeredgewidth=0.8,
                        elinewidth=0.8, capsize=2, zorder=4)
            rows.append(dict(panel=g, series=f"CDC, {role}", day=int(o.day), value=o.value, lo=o.lo, hi=o.hi))
        ax.axvline(31, color=RULE_GRAY, linewidth=0.5, zorder=0)
        ax.axvline(50, zorder=0, **HORIZON_LINE)
        ax.set_title(title)
        ax.set_xlim(-2, 64)
        ax.set_xticks([0, 10, 20, 30, 40, 50, 60])
        ax.set_ylim(0, 0.65)
        ax.set_yticks([0, 0.2, 0.4, 0.6])
        ax.grid(False)
    leg_ax = axes.flat[5]
    leg_ax.axis("off")
    handles = [
        (mlines.Line2D([], [], color=c_rule, linestyle=ls_rule, linewidth=1.2), fu.DISPLAY_NAMES["age_tiered"]
         + ",\nsimulated mean"),
        ((mpatches.Patch(facecolor=c_rule, alpha=BAND_ALPHA, linewidth=0),     # both bands (V5b)
          mpatches.Patch(facecolor=c_af, alpha=BAND_ALPHA, linewidth=0)), "95\\% intervals of the means\n(light bands)"),
        (mlines.Line2D([], [], color=c_af, linestyle=ls_af, linewidth=1.2),
         fu.DISPLAY_NAMES["all_free"] + ", simulated mean\n(panels c and d)"),
    ]
    for role, (text, marker, filled) in CDC.items():
        handles.append((mlines.Line2D([], [], color=INK, linestyle="none", marker=marker, markersize=4.5,
                                      markerfacecolor=INK if filled else "white", markeredgewidth=0.8), text))
    handles += [(mlines.Line2D([], [], color=RULE_GRAY, linewidth=0.5), "End of October (day 31)"),
                (mlines.Line2D([], [], **HORIZON_LINE), "End of the cost horizon (day 50)")]
    leg_ax.legend([h for h, _ in handles], [t for _, t in handles], loc="center left", frameon=False,
                  handlelength=2.4, handletextpad=0.6, labelspacing=0.55, borderaxespad=0.0,
                  handler_map={tuple: HandlerTuple(ndivide=None, pad=0.0)})
    fig.supxlabel("Days since 1 October 2022", fontsize=9)
    fig.supylabel("Share vaccinated at least once", fontsize=9)
    fu.save_fig(fig, NAME)
    fu.save_data(pd.DataFrame(rows), NAME)

    # Numbers for the manifest: simulated and observed at the three CDC dates
    for g in GROUPS:
        s = sim[(sim.policy == "age_tiered") & (sim.group == g)].set_index("day").value
        o = obs[obs.group == g].set_index("day").value
        print(g, " ".join(f"day {d}: sim {s[d]:.3f} CDC {o[d]:.3f}" for d in (0, 31, 61)))


if __name__ == "__main__":
    main()
