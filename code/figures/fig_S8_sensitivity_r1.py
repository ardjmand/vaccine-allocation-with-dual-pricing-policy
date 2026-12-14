"""
Supplement Figure S8.1 of revision 1: the saving
of all-free over the age-tiered subsidy rule under one-at-a-time changes of the case-study inputs. It replaces
old Figure 16 and is drawn at the old include width, 0.9\\linewidth (421 pt).

    python -B figures/fig_S8_sensitivity_r1.py      # run from code/

Reads RUN/eval/case/163f9d/report/full/case_sweep.csv (revision1.case_analysis report: simulated variants with
paired episodes, and re-costings of the 1,000 main test episodes; paired 95% percentile bootstrap intervals,
10,000 resamples) and calibration.json (the two uptake rates of the reading variants). Writes
exhibits/figures/case_sensitivity_r1.pdf and exhibits/figures/data/case_sensitivity_r1.csv.

Saving = cost of the rule minus cost of the policy (= -D of the report). Panel (a): all-free; panel (b): the network
heuristic with H = 10, which the two reading variants also ran. The cost views and illness-cost weightings of the
sweep file are in Table S8.3, not here. A value beyond the axis is drawn as an arrow at the edge with its number.
"""

import json

import matplotlib.lines as mlines
import pandas as pd

import figure_utils as fu

NAME = "case_sensitivity_r1"
CALIB = "163f9d"
CASE = fu.REV_EVAL_DIR / "case" / CALIB
WIDTH_IN = 0.9 * 468 / 72
ACC = {"pop": ("Population-average illness cost", "#2A649A", "o", 0.17),   # the two accents of the shared style
       "age": ("Age-specific illness cost", "#C07A2C", "s", -0.17)}
X_MIN, X_MAX = -1300, 6200
# A value beyond the axis (V5b): an arrow to the accounting's own marker, which sits on the right spine (G6V1-4: a
# marker inside the axis would read as a value), and the numbers of the row printed once, each after a glyph of its
# accounting's marker shape (filled circle, filled square)
GLYPH = {"pop": r"$\bullet$", "age": r"\rule{0.75ex}{0.75ex}"}
ARROW_FROM = X_MAX - 450           # arrow tails; the two markers share the spine, offset vertically by their rows


def labels(cal):
    sim = [("main", "Main instance"),
           ("read_tiered", rf"Uptake fit, adults paid ($\eta={cal['eta_read_tiered']}$)"),
           ("read_free", rf"Uptake fit, adults free ($\eta={cal['eta_read_free']}$)"),
           ("d_x0.5", r"Price sensitivity $\times 0.5$"), ("d_x1.5", r"Price sensitivity $\times 1.5$"),
           ("ve_x0.75", r"Vaccine effectiveness $\times 0.75$"), ("ve_x1.25", r"Vaccine effectiveness $\times 1.25$"),
           ("beta_x0.8", r"Infection rates $\times 0.8$"), ("beta_x1.2", r"Infection rates $\times 1.2$"),
           ("i0_2", "Initial infections: 2"), ("i0_10", "Initial infections: 10"),
           ("graph_redraw", "Graph redrawn in every episode")]
    recost = [("value of a life-year $100,000", r"Value of a life-year \$100,000"),
              ("value of a life-year $400,000", r"Value of a life-year \$400,000"),
              ("provision cost x0.5", r"Provision cost $\times 0.5$"), ("provision cost x2", r"Provision cost $\times 2$"),
              ("calendar-window accounting (Section 4.10)", "Doses charged to day 50")]
    return sim, recost


def draw(ax, rows, rows_out, panel):
    n, beyond = len(rows), {}
    for i, (variant, text, sub) in enumerate(rows):
        y = n - 1 - i
        for acc, (_, color, marker, dy) in ACC.items():
            r = sub[sub.accounting == acc]
            assert len(r) == 1, (variant, acc)
            r = r.iloc[0]
            s, lo, hi = -r.D_mean, -r.D_hi, -r.D_lo
            assert lo > X_MIN, (variant, acc, lo)
            rows_out.append(dict(panel=panel, variant=variant, label=text, accounting=acc, n=int(r.n),
                                 saving=s, lo=lo, hi=hi))
            if s <= X_MAX:
                ax.errorbar(s, y + dy, xerr=[[s - lo], [min(hi, X_MAX) - s]], fmt=marker, color=color,
                            markersize=4, elinewidth=0.9, capsize=2, zorder=3)
            else:      # off the axis: arrow to the marker on the spine; the numbers of the row are printed once, below
                yo = y + 1.5 * dy      # wider offset: the two markers share one x position and must not touch
                ax.annotate("", xy=(X_MAX, yo), xytext=(ARROW_FROM, yo), zorder=3,
                            arrowprops=dict(arrowstyle="-|>", color=color, lw=0.9, shrinkA=0, shrinkB=2.6,
                                            mutation_scale=6))
                ax.plot(X_MAX, yo, marker=marker, color=color, markersize=4, linestyle="none", zorder=4,
                        clip_on=False)
                beyond.setdefault(y, []).append(rf"{GLYPH[acc]}\,{s:,.0f} [{lo:,.0f}, {hi:,.0f}]")
    for y, texts in beyond.items():
        ax.text(ARROW_FROM - 120, y, r";\ \ ".join(texts), ha="right", va="center", fontsize=8,
                color="black", bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    ax.set_yticks(range(n))
    ax.set_yticklabels([t for _, t, _ in rows][::-1])
    ax.set_ylim(-0.6, n - 0.4)
    ax.axvline(0, color="black", linewidth=0.6, zorder=1)
    ax.grid(axis="x", color="#D9D9D9", linewidth=0.4)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)


def main():
    plt = fu.setup_mpl()
    plt.rcParams["savefig.bbox"] = "standard"      # keep the drawn width: the PDF is exactly the include width
    cal = json.loads((CASE / "calibration.json").read_text(encoding="utf-8"))
    sw = pd.read_csv(CASE / "report" / "full" / "case_sweep.csv")
    sim, recost = labels(cal)
    af = sw[sw.pair == "all_free - age_tiered"]
    h10 = sw[sw.pair == "network_heuristic - age_tiered"]
    rows_a = [(v, t, af[(af.variant == v) & (af.view == "net")]) for v, t in sim + recost]
    rows_b = [(v, t, h10[(h10.variant == v) & (h10.view == "net")]) for v, t in sim[:3]]
    assert set(h10.variant) == {"main", "read_tiered", "read_free"}
    kinds = af.groupby("variant").kind.first()
    assert all(kinds[v] == "simulated" for v, _ in sim) and all(kinds[v] == "re-costed" for v, _ in recost)

    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(WIDTH_IN, 5.3), sharex=True,
                                     gridspec_kw={"height_ratios": [len(rows_a), len(rows_b) + 0.6]})
    out = []
    draw(ax_a, rows_a, out, "a")
    draw(ax_b, rows_b, out, "b")
    for ax in (ax_a, ax_b):     # separate the main instance, the simulated variants and the re-costings
        n = len(ax.get_yticks())
        ax.axhline(n - 1.5, color="#BDBDBD", linewidth=0.5)
    ax_a.axhline(len(recost) - 0.5, color="#BDBDBD", linewidth=0.5)
    ax_a.set_title("(a) " + fu.DISPLAY_NAMES["all_free"], loc="left")
    ax_b.set_title("(b) " + fu.DISPLAY_NAMES["network_heuristic"] + r" ($H=10$)", loc="left")
    ax_b.set_xlim(X_MIN, X_MAX)
    ax_b.set_xticks(range(-1000, 6001, 1000))
    ax_b.set_xticklabels(["$" + f"{x:,}".replace(",", "{,}") + "$" for x in range(-1000, 6001, 1000)])
    ax_b.set_xlabel(r"Saving over the age-tiered subsidy rule (units of \$20 per episode)")
    handles = [mlines.Line2D([], [], color=c, marker=m, linestyle="none", markersize=4) for _, c, m, _ in ACC.values()]
    fig.legend(handles, [t for t, _, _, _ in ACC.values()], loc="outside upper center", ncol=2, frameon=False)
    fu.save_fig(fig, NAME)
    fu.save_data(pd.DataFrame(out), NAME)
    for r in out:
        print(f"{r['panel']} {r['variant']:42s} {r['accounting']} n={r['n']:4d} {r['saving']:9.1f} [{r['lo']:9.1f}, {r['hi']:9.1f}]")


if __name__ == "__main__":
    main()
