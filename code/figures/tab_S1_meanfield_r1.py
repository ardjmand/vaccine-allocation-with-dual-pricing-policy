"""
Table S1.2 (label tab:supp_mf_error): error of the mean-field approximation by population size N.

    cd code && python -B figures/tab_S1_meanfield_r1.py

Input: RUN/eval/summary/mf_table_S1_2.csv. Medians and
interquartile ranges over the 15 instances x 2 fixed actions at each N. Output:
exhibits/tables/tab_S1_mf_error.tex. Panel (a) holds the errors of the predictions, panel (b)
the two descriptions of the simulation; the table prints at \\scriptsize without scaling.
"""

import pandas as pd

from supp_tex_r1 import SUMMARY, bound_kind, cig, numg, write_fragment

ROWS = [  # (quantity in the CSV, row label)
    ("node", "Node level"),
    ("group", "Group level"),
    ("coarse", "Group level, coarse step"),
    ("node_vs_group", "Part: aggregation"),
    ("group_vs_coarse", "Part: time step"),
]
COLS = [  # (metric, scale, decimals)
    ("rmse_S", 100, 1), ("rmse_I", 100, 1), ("rmse_V", 100, 1), ("rmse_I_10", 100, 1),
    ("relerr_inf", 100, 0), ("relerr_vax", 100, 0),
]
SIM = [("extinct50_pct", 1, 1), ("mc_se_I", 100, 2)]


EXTRA = []   # bounds of a signed quantity that print with more decimals (for the note)


def cell(t, n, quantity, metric, scale, dec):
    """Median [q25, q75]. Only the relative errors are signed, so only their bounds follow the bound rule; the root mean square errors and the panel (b) quantities cannot be negative."""
    r = t[(t.N == n) & (t.quantity == quantity) & (t.metric == metric)]
    assert len(r) == 1, (n, quantity, metric)
    r = r.iloc[0]
    assert r.n_pairs == 30, (n, quantity, metric, r.n_pairs)
    lo, hi = r.q25 * scale, r.q75 * scale
    if metric.startswith("relerr"):
        EXTRA.extend(b for b in (lo, hi) if bound_kind(b, dec) == "extra")
        return f"{numg(r['median'] * scale, dec)} {cig(lo, hi, dec)}"
    assert min(r["median"], r.q25, r.q75) >= 0, (n, quantity, metric)
    return f"{numg(r['median'] * scale, dec)} [{numg(lo, dec)}, {numg(hi, dec)}]"


def main():
    t = pd.read_csv(SUMMARY / "mf_table_S1_2.csv")
    t = t[t.grouping == "N"]
    body, sim = [], []
    for n in sorted(t.N.unique()):
        for k, (quantity, label) in enumerate(ROWS):
            cells = [cell(t, n, quantity, m, s, d) for m, s, d in COLS]
            first = f"{int(n):,}" if k == 0 else ""
            body.append(" & ".join([first, label] + cells) + r" \\")
        if n != t.N.max():
            body.append(r"\addlinespace")
        sim.append(" & ".join([f"{int(n):,}"] + [cell(t, n, "simulation", m, s, d) for m, s, d in SIM]) + r" \\")
    text = r"""\begin{table}[!htbp]
\centering
\caption{Error of the mean-field approximation against the mean of 100 simulated episodes, by population size $N$. Medians [interquartile ranges] over the 15 instances and 2 fixed actions at each $N$.}
\label{tab:supp_mf_error}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}rlcccccc@{}}
\multicolumn{8}{l}{\emph{(a) Error of the predictions}} \\
\toprule
 & & \multicolumn{4}{c}{Root mean square error of the share in} & \multicolumn{2}{c}{Relative error at epoch 50 (\%)} \\
\cmidrule(lr){3-6}\cmidrule(lr){7-8}
$N$ & Prediction & $S$ & $I$ & $V$ & $I$, epochs 1--10 & Infections & Doses \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}

\medskip
\begin{tabular}{@{}rcc@{}}
\multicolumn{3}{l}{\emph{(b) The simulation}} \\
\toprule
 & No one infected at epoch 50 & Monte Carlo standard \\
$N$ & (\% of episodes) & error of $I$ ($\times 100$) \\
\midrule
""" + "\n".join(sim) + r"""
\bottomrule
\end{tabular}

\smallskip
\parbox{\linewidth}{\footnotesize Root mean square errors: percentage points of the share. Relative error: predicted over simulated cumulative count, minus one (part rows: second prediction over first).""" + (
        r" Extra decimals show the sign of a bound near zero." if EXTRA else "") + r"""}
\end{table}"""
    write_fragment("tab_S1_mf_error", text)


if __name__ == "__main__":
    main()
