"""
Supplement Section S12 (revision 1): the exact optimum on the 20 small instances and the constant
action vectors on Set A.

    python -B -m figures.tab_S12_exact_r1        (from code/)

Reads RUN/eval/summary/exact_gaps.csv, exact_summary.json, const_vectors.csv and const_summary.json
, and the rows of Trust-gated PPO (ten agents) from r2p_setA_exact_gaps.csv and
r2p_setA_const_vectors.csv (revision1.r2p_setA; the stored files stay unchanged). Writes
exhibits/tables/tab_S12_exact_r1.tex and tab_S12_const_r1.tex.
"""

import pandas as pd

from figures.table_utils_r1 import SUMMARY_DIR, interval, load_json, num, tex_name, write_table

TG, TG_AGENTS = "TGI30", [f"TGI30_s{k}" for k in range(1, 11)]   # the parity rows


def with_parity(stored_name, new_name, col):
    """A stored summary with the rows of Trust-gated PPO (column `col` in TGI30, TGI30_s1-s10) appended from its
    r2p_setA_ twin; every other row of the twin must equal the stored row."""
    old, new = pd.read_csv(SUMMARY_DIR / stored_name), pd.read_csv(SUMMARY_DIR / new_name)
    is_tg = new[col].isin([TG] + TG_AGENTS)
    assert is_tg.any() and not old[col].isin([TG] + TG_AGENTS).any()
    pd.testing.assert_frame_equal(new[~is_tg].reset_index(drop=True), old, check_exact=False, rtol=1e-12)
    return pd.concat([old, new[is_tg]], ignore_index=True)


def exact_table():
    e = with_parity("exact_gaps.csv", "r2p_setA_exact_gaps.csv", "row").set_index("row")
    s = load_json(SUMMARY_DIR / "exact_summary.json")
    opt_mean = float(e.loc["exact_optimal", "mean_opt"])
    fixed = e[(e["kind"] == "fixed") & (e.index != "exact_optimal")].sort_values("gap")

    def row(label, r, seed_range=False):
        exact = num(r["exact_gap"], 2) if pd.notna(r["exact_gap"]) else "--"
        rng = interval(r["seed_gap_min"], r["seed_gap_max"], 2) if seed_range else "--"
        return (f"{label} & {num(r['mean_sim'], 2)} & {num(r['gap'], 2)} & {num(r['gap_mc_se'], 2)} & "
                f"{exact} & {rng} \\\\")

    body = [r"Policy & \makecell[r]{Mean\\cost} & \makecell[r]{Gap to the\\optimum} & \makecell[r]{Monte\\Carlo SE} & "
            r"\makecell[r]{Exact\\gap} & \makecell[r]{Agent range\\of the gap} \\",
            r"\midrule",
            row(tex_name("exact_optimal"), e.loc["exact_optimal"])]
    for key, r in fixed.iterrows():
        label = tex_name("Network heuristic (H = 10)", is_key=False) if key == "network_heuristic" else tex_name(key)
        body.append(row(label, r))
    body.append(r"\midrule")
    for arm in ("G", "P", TG):
        body.append(row(f"{tex_name(arm)} ({int(e.loc[arm, 'n_seeds'])} agents)", e.loc[arm], seed_range=True))
    b = e.loc["best_constant_exact"]
    body.append(r"\midrule")
    body.append(f"{tex_name('oracle_const')} (exact) & -- & -- & -- & {num(b['exact_gap'], 2)} & -- \\\\")
    sc = s["simulator_check"]
    note = (f"Mean optimum {num(opt_mean, 2)}. The simulated optimal policy differs from its expected cost by "
            f"{num(sc['sim_minus_exact'], 4, sign=True)} (Monte Carlo SE {num(sc['mc_se'], 2)}).")
    write_table("tab_S12_exact_r1",
                f"Gap to the exact optimum on {s['n_instances']} small instances (planner's net cost per episode). "
                "Agent ranges give the gaps of the best and the worst agent of each method.",
                "tab:supp_exact_gap", "\n".join(body), "lrrrrr", note=note)


def const_table():
    c = with_parity("const_vectors.csv", "r2p_setA_const_vectors.csv", "other")
    s = load_json(SUMMARY_DIR / "const_summary.json")
    c = c[c["vector"] == "oracle_const"].set_index(["view", "other"])
    order = [("G", "(5 agents)"), ("P", "(5 agents)"), ("G10", "(10 agents)"), ("P10", "(10 agents)"),
             (TG, "(10 agents)"), ("threshold_rule_paid", ""), ("threshold_rule_free", ""), ("network_heuristic", ""),
             ("network_heuristic_H30", ""), ("all_free", "")]
    best = {v: float(c.loc[v].iloc[0]["mean_a"]) for v in ("net", "provision")}
    body = [r" & \multicolumn{2}{c}{Planner's net cost} & \multicolumn{2}{c}{Provision-cost view} \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
            r"Policy & Mean & \makecell[r]{Best vector\\minus policy} & Mean & "
            r"\makecell[r]{Best vector\\minus policy} \\",
            r"\midrule",
            f"{tex_name('oracle_const')} & {num(best['net'])} & -- & {num(best['provision'])} & -- \\\\"]
    for key, extra in order:
        label = tex_name("Network heuristic (H = 10)", is_key=False) if key == "network_heuristic" else tex_name(key)
        cells = []
        for view in ("net", "provision"):
            r = c.loc[(view, key)]
            cells += [num(r["mean_b"]), f"{num(r['mean_diff'])} {interval(r['ci_low'], r['ci_high'])}"]
        body.append(f"{label} {extra}".strip() + " & " + " & ".join(cells) + r" \\")
    o, d = s["oracle"], s["deployable"]
    assert set(d["bits"]) == {"1"}   # the deployable vector designates every group free (the text says so)
    n_af, n_ap = (round(o[k] * o["n_instances"]) for k in ("share_all_free", "share_all_paid"))
    note = (f"The best vector is all free on {n_af} and all paid on {n_ap} of the {o['n_instances']} instances; its "
            f"mean net cost on the selection episodes is {num(o['selection_mean_net'])}. Intervals: two-level bootstrap "
            f"95\\% (agents, then instances).")
    write_table("tab_S12_const_r1",
                "The best constant action vector per instance against the learners and the fixed rules on Set A, "
                "under both cost views (negative: the best vector is cheaper).",
                "tab:supp_const_vectors", "\n".join(body), "lrrrr", note=note, resize=True, tabcolsep="4pt")


if __name__ == "__main__":
    exact_table()
    const_table()
