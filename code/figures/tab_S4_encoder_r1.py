"""
Table S4.3 (label tab:gnn_value, moved from the main text): value of the graph encoder on Set A.

    cd code && python -B figures/tab_S4_encoder_r1.py

Inputs: RUN/eval/summary/encoder.csv and rewiring.csv. Set A test
episodes 0-4; every difference is a paired change in percent of the reference mean, with the two-level
(seeds, then instances) 95% interval of 10,000 draws (instances only for the network heuristic). Output:
exhibits/tables/tab_S4_encoder.tex. Percentages print with two decimals,
and the share free with two, as in every table; the table prints
at \\scriptsize without scaling, with a centered Agents column and 11 pt between the Mean, Net and Provision
columns, so that a dash or a minus sign cannot be read as a subtraction; the Share free header
takes two lines, so that the table still fits the text width.
The rewired rows of Trust-gated PPO (ten agents, f = 1) come from
RUN/eval/summary/r2p_robust_rewiring.csv (revision1/r2p_robust.py).
"""

import pandas as pd

from supp_tex_r1 import NOISE, SUMMARY, bound_kind, cig, load_json, num, numg, write_fragment
from revision1.settings import EVAL_DIR

ENCODERS = [("G100", "Graph convolution (reference)"), ("MLP", "No edges"),
            ("MLPDEG", "No edges, node degree"), ("GAT", "Graph attention")]
PURE = [("P100", r"Graph convolution (reference)$^{a}$"), ("PMLP", "No edges")]
REWIRED = [("G", "Guided PPO"), ("P", "Pure PPO"), ("TGI30", "Trust-gated PPO"),
           ("network_heuristic", r"Network heuristic ($H=10$)"),
           ("GAT", "Graph attention"), ("MLPDEG", "No edges, node degree")]
READING = {"tied": "tied", "undecided": "undecided", "costlier, not beyond the margin": "costlier but not beyond the margin"}
GAP = r"@{\hspace{11pt}}"   # 7 pt more than the 4 pt between two columns at \tabcolsep 2 pt


EXTRA, ZERO = [], []   # bounds that print with more decimals; rows with a bound that is exactly zero


def pct(r):
    kinds = [bound_kind(b, 2) for b in (r.pct_lo, r.pct_hi)]
    EXTRA.extend(k for k in kinds if k == "extra")
    if "zero" in kinds:
        ZERO.append(r)
    return f"{numg(r.pct, 2)} {cig(r.pct_lo, r.pct_hi, 2)}"


def bound_notes():
    """Sentences for the bounds that print as an exact zero (only rows in which every instance ties) and for
    the bounds that print with more decimals."""
    out = ""
    if ZERO:   # a row of exact zeros ties on every instance, as its W/L/T column shows
        assert all(max(abs(r.pct), abs(r.pct_lo), abs(r.pct_hi)) < NOISE and r.n_lower == r.n_higher == 0
                   for r in ZERO)
    if EXTRA:
        out += r" Extra decimals show the sign of a bound near zero."
    return out


def readings(enc, rew):
    """The readings of the +-2% rule that the text of Section S4 states: every encoder comparison is undecided,
    and the rewired comparisons are tied except the ones named (each with the same reading in both views)."""
    classes = {enc.loc[(k, v)].margin_class for k, _ in ENCODERS[1:] + PURE[1:] for v in ("net", "provision")}
    assert classes == {"undecided"}, classes
    names = dict(REWIRED)
    other = []
    for (arm, kind, view), r in rew.iterrows():
        if r.margin_class != "tied" and view == "net":
            assert rew.loc[(arm, kind, "provision")].margin_class == r.margin_class
            assert r.margin_class == "costlier, not beyond the margin"
            other.append(f"{names[arm][0].lower() + names[arm][1:]} with {kind} rewiring, which is "
                         + READING[r.margin_class] + r" in both views (its interval lies above zero but not "
                         r"wholly above $+2\%$)")
    return (r"Readings of the $\pm2\%$ rule: every encoder comparison is undecided in both views, and every "
            r"rewired comparison is tied in both views" + (", except " + " and ".join(other) if other else "") + ".")


def agents(n, key):
    """Number of agents; the network heuristic is one deterministic rule, so it has none."""
    return "--" if key == "network_heuristic" else str(n)


def main():
    enc = pd.read_csv(SUMMARY / "encoder.csv").set_index(["variant", "view"])
    rew = pd.concat([pd.read_csv(SUMMARY / f) for f in ("rewiring.csv", "r2p_robust_rewiring.csv")])
    rew = rew[rew.f == 1.0].set_index(["arm", "rewiring", "view"])
    first = enc.iloc[0]
    n_inst = int(first.n_lower + first.n_higher + first.n_ties)
    rows = [r"\multicolumn{6}{l}{\emph{Encoder of Guided PPO, each trained for 100{,}000 steps}} \\"]
    ref = enc.loc[("MLP", "net")]
    rows.append(f"{ENCODERS[0][1]} & {ref.n_seeds_reference} & {num(ref.mean_reference)} & -- & -- & "
                f"{ref.share_free_reference:.2f} \\\\")
    for key, label in ENCODERS[1:]:
        net, prov = enc.loc[(key, "net")], enc.loc[(key, "provision")]
        assert net.reference == "G100" and abs(net.mean_reference - ref.mean_reference) < 1e-9
        rows.append(f"{label} & {net.n_seeds_variant} & {num(net.mean_variant)} & {pct(net)} & {pct(prov)} & "
                    f"{net.share_free_variant:.2f} \\\\")
    rows.append(r"\multicolumn{6}{l}{\emph{Encoder of Pure PPO, trained without guidance}} \\")
    net, prov = enc.loc[("PMLP", "net")], enc.loc[("PMLP", "provision")]
    assert net.reference == "P100"
    rows.append(f"{PURE[0][1]} & {net.n_seeds_reference} & {num(net.mean_reference)} & -- & -- & "
                f"{net.share_free_reference:.2f} \\\\")
    rows.append(f"{PURE[1][1]} & {net.n_seeds_variant} & {num(net.mean_variant)} & {pct(net)} & {pct(prov)} & "
                f"{net.share_free_variant:.2f} \\\\")
    rows.append(r"\multicolumn{6}{l}{\emph{Observed edges rewired ($f=1$), against the same policy with the true edges}$^{b}$} \\")
    for key, label in REWIRED:
        for kind in ("degree-preserving", "random"):
            net, prov = rew.loc[(key, kind, "net")], rew.loc[(key, kind, "provision")]
            assert (net.n_seeds == 1) == (key == "network_heuristic")
            rows.append(f"{label}, {kind} & {agents(net.n_seeds, key)} & {num(net.mean_variant)} & {pct(net)} & "
                        f"{pct(prov)} & {net.share_free_rewired:.2f} \\\\")
            assert net.n_lower + net.n_higher + net.n_ties == n_inst
    # P100 = P_s1-s4 at their checkpoints selected on the validation set, plus P_s5 at 100k (amendment (i))
    p_steps = [load_json(EVAL_DIR / "selection" / f"ppo_P_s{k}.json")["selected_step"] for k in range(1, 5)]
    assert enc.loc[("PMLP", "net")].reference_labels == "P_s1;P_s2;P_s3;P_s4;P100_s5"
    readings(enc, rew)   # checks the readings that the text states
    text = r"""\begin{table}[!htbp]
\centering
\caption{Value of the graph encoder on the benchmark (Set~A, episodes 0--4). Each difference is the paired change in mean cost against the reference of its block, in percent of the reference mean.}
\label{tab:gnn_value}
\scriptsize
\setlength{\tabcolsep}{2pt}
\begin{tabular}{@{}lcr""" + GAP + "r" + GAP + r"""rr@{}}
\toprule
 & & Mean & \multicolumn{2}{c}{Difference (\%) [95\% CI]} & Share \\
\cmidrule(lr){4-5}
Variant & Agents & net cost & Net cost & Provision view & free \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}

\smallskip
\parbox{\linewidth}{\footnotesize""" + bound_notes() + r""" $^{a}$Four agents at their selected checkpoints (""" + num(max(p_steps)) + r""" steps or fewer), one at 100{,}000 steps. $^{b}$The simulator keeps the true graph.}
\end{table}"""
    write_fragment("tab_S4_encoder", text)


if __name__ == "__main__":
    main()
