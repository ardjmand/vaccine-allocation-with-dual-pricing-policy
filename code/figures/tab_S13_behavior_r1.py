"""
Supplement Section S13 (revision 1): policy behavior and agreement with the network heuristic.

    python -B -m figures.tab_S13_behavior_r1        (from code/)

Reads RUN/eval/summary/behavior_arms.csv, agreement.csv, decomposition.csv and,
once run O1 has ended, repeat_doses.json. Writes four fragments to
exhibits/tables/:
  tab_S13_switching_r1    status changes and evenness of free eligibility (submitted Tables 8-9, merged)
  tab_S13_repeat_r1       repeat doses on Set A
  tab_S13_agreement_r1    agreement with the H = 10 heuristic's designation in the same state
  tab_S13_decomposition_r1  cost components of the learners against the H = 10 heuristic and all-free; on the
                          second test set, the three training methods against all-free (r53_heldout_decomposition.csv
                          and r53_heldout_panel.csv of revision1.r53_analyses heldout)
Rerun after O1 and O2 end (and after revision1.behavior agreement is rerun) to fill the pending rows.
The Trust-gated PPO rows (ten agents) come from r2p_behavior_arms.csv (switching),
r2p_behavior_agreement.csv (agreement with its own teacher, the H = 30 heuristic) and
r2p_behavior_decomposition.csv (first test set) of revision1.r2p_behavior; the stored files stay as they are.
"""

import pandas as pd

from figures.table_utils_r1 import (PENDING, SUMMARY_DIR, interval, load_json, num, pct, tex_name, wlt,
                                    write_table)

H10_NAME = tex_name("Network heuristic (H = 10)", is_key=False)
POLICIES = ["G", "P", "TGI30", "network_heuristic", "network_heuristic_H30", "all_free"]
AGENTS = {"G": 5, "P": 5, "TGI30": 10}
SCOPES = [("set_A_main", "Set A"),
          ("U8", "First test set (704 instances)"),
          ("set_B_stable", "Set B, stable stratum (first test set)"),
          ("set_B_borderline", "Set B, borderline stratum (first test set)"),
          ("set_B_unstable", "Set B, unstable stratum (first test set)")]


def name(key):
    return H10_NAME if key == "network_heuristic" else tex_name(key)


def switching_table():
    b = pd.concat([pd.read_csv(SUMMARY_DIR / f) for f in ("behavior_arms.csv", "r2p_behavior_arms.csv")]
                  ).set_index(["scope", "arm"])
    assert b.index.is_unique
    body = [r"Policy & \makecell[r]{Share\\free} & \makecell[r]{Agent\\range} & \makecell[r]{Changes\\per group} & "
            r"\makecell[r]{Dwell\\time\\(epochs)} & \makecell[r]{Groups\\that never\\switch} & "
            r"\makecell[r]{Gini of\\free\\shares} & \makecell[r]{Infection\\events} & \makecell[r]{of which\\breakthrough} \\"]
    for scope, title in SCOPES:
        body += [r"\midrule", rf"\multicolumn{{9}}{{l}}{{\emph{{{title}}}}} \\"]
        for arm in POLICIES:
            r = b.loc[(scope, arm)]
            rng = interval(r["share_free_seed_min"], r["share_free_seed_max"], 2) if r["n_seeds"] > 1 else "--"
            body.append(f"{name(arm)} & {num(r['share_free'], 2)} & {rng} & {num(r['changes_per_group'], 2)} & "
                        f"{num(r['dwell_epochs'], 1)} & {num(r['groups_never_switch'], 2)} & "
                        f"{num(r['gini_free_shares'], 2)} & {num(r['events_per_person'], 3)} & "
                        f"{num(r['v_to_i_per_person'], 3)} \\\\")
    note = (f"Learners: mean over the first five agents ({tex_name('TGI30')}: its ten agents). Dwell time: mean run of epochs with one status. "
            "Gini: across an instance's groups, of their shares of epochs free. Infection events: S$\\to$I plus "
            "V$\\to$I per person per episode.")
    write_table("tab_S13_switching_r1",
                "Status changes, evenness of free eligibility and infection events per person, by policy. "
                "The all-free baseline never changes a status.",
                "tab:supp_switching", "\n".join(body), "lrrrrrrrr", note=note, resize=True, tabcolsep="4pt")


def repeat_table():
    path = SUMMARY_DIR / "repeat_doses.json"
    body = [r"Policy & \makecell[r]{Repeat doses, share\\of all doses (\%)} & \makecell[r]{Agent\\range (\%)} & "
            r"\makecell[r]{Share of dosed persons with\\two or more doses (\%)} & \makecell[r]{Repeat doses\\per episode} \\",
            r"\midrule"]
    if path.exists():
        d = load_json(path)
        g, per = d["guided_5_seeds"], d["per_label"]
        pooled = g["pooled"]
        body.append(f"{tex_name('G')} (5 agents) & {pct(g['mean_of_seed_shares'], 1)} & "
                    f"{interval(100 * g['seed_min'], 100 * g['seed_max'], 1)} & "
                    f"{pct(pooled['share_of_dosed_persons_with_2plus'], 1)} & "
                    f"{num(pooled['doses_repeat_per_episode'])} \\\\")
        af = per["all_free"]
        body.append(f"{tex_name('all_free')} & {pct(af['share_repeat'], 1)} & -- & "
                    f"{pct(af['share_of_dosed_persons_with_2plus'], 1)} & {num(af['doses_repeat_per_episode'])} \\\\")
        eps = d["episodes"]
        note = (f"Episodes {eps[0]}--{eps[-1]} of each instance; shares are ratios of sums over the episodes. "
                f"For {tex_name('G')}, the share of all doses is the mean of the five agents' shares; the other two "
                f"columns pool the agents.")
    else:
        body += [f"{tex_name('G')} (5 agents) & {PENDING} & {PENDING} & {PENDING} & {PENDING} \\\\",
                 f"{tex_name('all_free')} & {PENDING} & -- & {PENDING} & {PENDING} \\\\"]
        note = (f"{PENDING}: the count of repeat doses on Set A had not ended when this table was built; rerun the "
                f"table script after it ends.")
    write_table("tab_S13_repeat_r1",
                "Repeat doses on Set A: doses given to a person who already had a dose earlier in the same episode.",
                "tab:supp_repeat_doses", "\n".join(body), "lrrrr", note=note)


def agreement_table():
    a = pd.concat([pd.read_csv(SUMMARY_DIR / f) for f in ("agreement.csv", "r2p_behavior_agreement.csv")],
                  ignore_index=True)
    a = a[a["seed"].astype(str).str.startswith("mean of")]
    assert (a[a["arm"] == "TGI30"]["teacher"] == "network_heuristic_H30").all()
    scopes = [("set_A_main", "Set A"), ("set_B_stable", "Set B, stable"), ("set_B_borderline", "Set B, borderline"),
              ("set_B_unstable", "Set B, unstable"), ("set_B", "Set B, all strata")]
    head = (r"Scope & \makecell[r]{Agree-\\ment} & \makecell[r]{Agent\\range} & "
            + " & ".join(rf"\makecell[r]{{Rank\\{k}}}" for k in range(1, 6))
            + r" & \makecell[r]{Learner\\free} & \makecell[r]{Heuristic\\free} \\")
    body = [head]
    for arm in ("G", "P", "TGI30"):
        teacher = r", against the network heuristic ($H=30$)" if arm == "TGI30" else ""
        body += [r"\midrule", rf"\multicolumn{{10}}{{l}}{{\emph{{{tex_name(arm)} ({AGENTS[arm]} agents){teacher}}}}} \\"]
        rows = a[a["arm"] == arm]
        if rows.empty:
            body.append(rf"All scopes & \multicolumn{{9}}{{l}}{{{PENDING}}} \\")
            continue
        for scope, title in scopes:
            s = rows[rows["scope"] == scope]
            if s.empty:
                continue
            al = s[s["split_kind"] == "all"].iloc[0]
            ranks = s[s["split_kind"] == "d_rank"].set_index(s[s["split_kind"] == "d_rank"]["split"].astype(int))
            cells = [num(al["agreement"], 2), interval(al["agreement_seed_min"], al["agreement_seed_max"], 2)]
            cells += [num(ranks.loc[k, "agreement"], 2) for k in range(1, 6)]
            cells += [num(al["learner_free"], 2), num(al["teacher_free"], 2)]
            body.append(f"{title} & " + " & ".join(cells) + r" \\")
    band = a[(a["arm"] == "G") & (a["split_kind"] == "infected_band")]
    body += [r"\midrule", r"\multicolumn{10}{l}{\emph{" + tex_name("G")
             + r" (5 agents), Set A, by the infected share at the decision}} \\"]
    if band.empty:
        body.append(rf"All bands & \multicolumn{{9}}{{l}}{{{PENDING}}} \\")
    else:
        for _, r in band.iterrows():
            share = str(r["split"]).replace("%", r"\%").replace("-", "--")
            body.append(f"{share} & {num(r['agreement'], 2)} & "
                        f"{interval(r['agreement_seed_min'], r['agreement_seed_max'], 2)} & "
                        rf"\multicolumn{{5}}{{c}}{{{num(r['n_cells'])} cells}} & "
                        f"{num(r['learner_free'], 2)} & {num(r['teacher_free'], 2)} \\\\")
    note = ("Episodes 0--4. Agreement: share of (decision, group) cells with the same designation; mean over the "
            "agents. Rank: the group's rank of price sensitivity within the instance (1: least sensitive). Learner "
            "free, heuristic free: shares of cells designated free.")
    write_table("tab_S13_agreement_r1",
                "Agreement of the learners' designations with those of the network heuristic ($H=10$; $H=30$ for "
                f"{tex_name('TGI30')}) in the same states, by scope and by the group's rank of price sensitivity.",
                "tab:supp_agreement", "\n".join(body), "lrrrrrrrrr", note=note, resize=True)


def decomposition_table():
    d = pd.concat([pd.read_csv(SUMMARY_DIR / f) for f in ("decomposition.csv", "r2p_behavior_decomposition.csv")]
                  ).set_index(["scope", "arm", "reference", "component"])
    assert d.index.is_unique
    comps = [("illness_cost", "Illness cost"), ("subsidy_outlay", "Subsidy outlay"), ("receipts", "Receipts"),
             ("net_cost", "Net cost"), ("provision_cost", "Provision cost")]
    blocks = [("set_A_main", "Set A, five agents per learner",
               [("G", "network_heuristic"), ("G", "all_free"), ("G", "P"), ("P", "network_heuristic"),
                ("P", "all_free")]),
              ("U8", "First test set (704 instances), ten agents per learner",
               [("G10", "network_heuristic"), ("G10", "all_free"), ("G10", "P10"), ("P10", "network_heuristic"),
                ("P10", "all_free"), ("TGI30", "network_heuristic"), ("TGI30", "all_free")])]
    body = ["Difference & " + " & ".join(c for _, c in comps) + r" & \makecell[r]{Net cost,\\\% of all free} \\"]
    for scope, title, pairs in blocks:
        body += [r"\midrule", rf"\multicolumn{{7}}{{l}}{{\emph{{{title}}}}} \\"]
        for arm, ref in pairs:
            ref_name = name(ref).replace(" ($H", r"\\($H")   # the heuristic's name on two lines
            label = rf"\makecell[l]{{{name(arm)} $-$\\{ref_name}}}"
            cells = []
            for comp, _ in comps:
                r = d.loc[(scope, arm, ref, comp)]
                cells.append(rf"\makecell[r]{{{num(r['diff'])}\\{{}}{interval(r['ci_low'], r['ci_high'])}}}")
            cells.append(num(d.loc[(scope, arm, ref, "net_cost"), "pct_of_all_free_net_cost"], 1))
            body.append(f"{label} & " + " & ".join(cells) + r" \\")
    af = {s: d.xs(s, level="scope")["all_free_mean_net_cost"].iloc[0] for s, _, _ in blocks}
    assert all(d.xs(s, level="scope")["all_free_mean_net_cost"].eq(af[s]).all() for s, _, _ in blocks)
    # Second test set: the three training methods against all free. Illness cost, subsidy outlay and receipts come
    # from r53_heldout_decomposition.csv; net cost and provision cost (the provision-cost view) from
    # r53_heldout_panel.csv, row "all". Each file has its own bootstrap draws (agents, then instances).
    hd = pd.read_csv(SUMMARY_DIR / "r53_heldout_decomposition.csv").set_index(["arm", "component"])
    hp = pd.read_csv(SUMMARY_DIR / "r53_heldout_panel.csv").set_index(["policy", "view", "row"])
    assert (hd["reference"] == "all_free").all() and (hd["n"] == 704).all() and (hd["agents"] == 10).all()
    af["X"] = hp.loc[("all_free", "net", "all"), "mean"]
    body += [r"\midrule", r"\multicolumn{7}{l}{\emph{Second test set (704 instances), ten agents per training method}} \\"]
    for arm in ("P10", "G10", "TGI30"):
        c = {k: hd.loc[(arm, k)] for k in ("illness_cost", "subsidy_outlay", "receipts", "provision_charge")}
        v = {k: hp.loc[(arm, k, "all")] for k in ("net", "prov")}
        assert abs(c["illness_cost"]["diff"] + c["subsidy_outlay"]["diff"] - c["receipts"]["diff"]
                   - v["net"]["mean_diff"]) < 1e-6
        assert abs(v["net"]["mean_diff"] + c["provision_charge"]["diff"] - v["prov"]["mean_diff"]) < 1e-6
        cells = [rf"\makecell[r]{{{num(c[k]['diff'])}\\{{}}{interval(c[k]['diff_lo'], c[k]['diff_hi'])}}}"
                 for k in ("illness_cost", "subsidy_outlay", "receipts")]
        cells += [rf"\makecell[r]{{{num(v[k]['mean_diff'])}\\{{}}{interval(v[k]['diff_lo'], v[k]['diff_hi'])}}}"
                  for k in ("net", "prov")]
        cells.append(num(v["net"]["pct"], 1))
        body.append(rf"\makecell[l]{{{name(arm)} $-$\\{name('all_free')}}} & " + " & ".join(cells) + r" \\")
    note = ("Provision cost: net cost plus $c_V$ per paid dose. Last column: \\% of the scope's mean all-free net cost "
            f"({num(af['set_A_main'])} on Set A, {num(af['U8'])} on the first test set, {num(af['X'])} on the second "
            f"test set).")
    write_table("tab_S13_decomposition_r1",
                "Cost components of the learners against the network heuristic ($H=10$), the all-free baseline and "
                "each other.",
                "tab:supp_decomposition", "\n".join(body), "lrrrrrr", note=note, resize=True, tabcolsep="4pt")


if __name__ == "__main__":
    switching_table()
    repeat_table()
    agreement_table()
    decomposition_table()
