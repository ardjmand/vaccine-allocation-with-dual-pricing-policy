"""
Main Table 8:
the learned arms minus pure PPO on the first test set, split by the quality of the H = 10 heuristic.

    python -B figures/tab_guidance_r1.py    # run from code/

Writes exhibits/tables/guidance_r1.tex. One row per comparison, with the planner's net cost and the
provision-cost view side by side: n and the mean relative difference with its 95% interval. The
Holm p, seed-level p and Result columns moved to Table S14.2 (decision D1); the one seed-level result that the main text
keeps is stated in Section 7.8, not here.

Rows: Guided PPO (H = 10 teacher) minus pure PPO: the pattern correlation (GF1), where the H = 10 heuristic beat all
free on separate episodes (GF2), the other instances (GF2 on T-), Set A' (GF3) and all eight sets (GF4); the same five
rows for Trust-gated PPO (ten agents), from the parity runs (RUN/eval/summary/r2p_first_firsttest_tg.json,
written by revision1.r2p_first gf with the estimator and the bootstrap draws of the guided rows; the split and its n
are those of the guided rows, because the H = 10 heuristic's gate episodes define them);
then all eight sets for Guided PPO (H = 30 teacher) (GF6) and Potential-guided PPO (GF5), and the pattern correlation
of the no-teacher control (S-chk1), the only all-instance number stored for that arm.

Inputs (read only, never written): RUN/eval/guidance/GF.json, S-prov.json and S-chk.json, and
RUN/eval/summary/r2p_first_firsttest_tg.json. GF.json and S-prov.json must agree on every provision-view number
(checked).
"""

import json
import os
import re

from figure_utils import DISPLAY_NAMES, REPO, REV_EVAL_DIR

TABLE_DIR = REPO / "exhibits" / "tables"
GUIDANCE = REV_EVAL_DIR / "guidance"
TG_FIRST = REV_EVAL_DIR / "summary" / "r2p_first_firsttest_tg.json"   # revision1.r2p_first gf

# This table names both teachers of the decaying-weight design, so the two guided arms are
# "Guided PPO (H = 10 teacher)" and "Guided PPO (H = 30 teacher)".
G10, GH = (re.sub(r"H = (\d+)", r"$H=\1$", DISPLAY_NAMES[k]) for k in ("G10_teacher", "GH"))
assert G10 == GH.replace("30", "10"), (G10, GH)
TG = DISPLAY_NAMES["TGI30"]

SPLIT_ROWS = [  # (test id, row label)
    ("GF1", "Pattern over the eight sets"),
    ("GF2", r"Where the network heuristic ($H=10$) beat all free"),
    ("T-", "Other instances"),
    ("GF3", "Set A$'$"),
    ("GF4", "All eight sets"),
]
OTHER_ROWS = [("GF6", GH), ("GF5", DISPLAY_NAMES["SH150"])]
VIEWS = ["net", "prov"]
ZERO = 1e-9  # |value| in % below this is float noise around an exact 0


def signed(x, dec=1, bound=False):
    """$-$2.3 or +0.7; an interval bound that is not zero but rounds to zero gets up to three more decimals."""
    if abs(x) < ZERO:
        return f"{0:.{dec}f}"
    if bound and round(x, dec) == 0:
        dec = next((d for d in range(dec + 1, dec + 4) if round(x, d) != 0), dec + 3)
    return ("$-$" if x < 0 else "+") + f"{abs(x):,.{dec}f}"


def load():
    out = {}
    for fam in ("GF", "S-prov", "S-chk"):
        with open(GUIDANCE / f"{fam}.json", encoding="utf-8") as f:
            out[fam] = json.load(f)
    return out["GF"], out["S-prov"], out["S-chk"]


def check(gf, sprov, chk):
    assert gf["family"] == "GF" and gf["holm_m"] == 6 and sprov["holm_m"] == 6
    ids = [t["id"] for t in gf["views"]["net"]]
    assert ids == ["GF1", "GF2", "GF3", "GF4", "GF5", "GF6"], ids
    assert gf["views"]["prov"] == sprov["views"]["prov"], "GF.json and S-prov.json disagree"
    for t in gf["views"]["net"] + gf["views"]["prov"]:
        assert t["completed"], t["id"]
    t2 = {v: next(t for t in gf["views"][v] if t["id"] == "GF2") for v in VIEWS}
    for v in VIEWS:
        assert t2[v]["n"] + t2[v]["t_minus"]["n"] == 704
        c = chk["views"][v][0]
        assert c["id"] == "S-chk1" and c["completed"] and all(s.startswith("PRIOR150_") for s in c["arms"][2])
        assert abs(c["rho_bar_guided"] - next(t for t in gf["views"][v] if t["id"] == "GF1")["statistic"]) < 1e-12


def tests(gf):
    out = {}
    for v in VIEWS:
        for t in gf["views"][v]:
            out[(t["id"], v)] = t
        gf2 = out[("GF2", v)]
        out[("T-", v)] = dict(gf2["t_minus"], arms=gf2["arms"])
    return out


def cell(test_id, t):
    if test_id == "GF1":
        return rf"\multicolumn{{1}}{{c}}{{correlation {t['statistic']:.2f}}}"
    return f"{signed(100 * t['mean_x'])} [{signed(100 * t['mean_x_ci'][0], bound=True)}, " \
           f"{signed(100 * t['mean_x_ci'][1], bound=True)}]"


def build(gf, chk, tg):
    T = tests(gf)
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Learned arms minus Pure PPO on the first test set (704 instances), overall and where the network "
        r"heuristic with $H=10$ beat all free. Results on this set are exploratory.}",
        r"\label{tab:guidance_tests}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{adjustbox}{max width=\textwidth}",
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Net} & \multicolumn{2}{c}{Prov.} \\",
        r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
        r"Comparison & $n$ & \makecell[r]{Mean relative\\difference, \% [95\%]} & $n$ & "
        r"\makecell[r]{Mean relative\\difference, \% [95\%]} \\",
    ]
    for arm, head in (("G10", f"{G10} minus Pure PPO"), ("TGI30", f"{TG} minus Pure PPO")):
        lines += [r"\midrule", rf"\multicolumn{{5}}{{@{{}}l}}{{\emph{{{head}}}}} \\"]
        for test_id, label in SPLIT_ROWS:
            cells = [r"\quad " + label]
            for v in VIEWS:
                t = T[(test_id, v)]
                if arm == "TGI30":   # parity runs: the same rows, statistics and draws
                    assert tg["gf"][v][test_id]["n"] == t["n"]   # the split of the H = 10 gate episodes
                    t = tg["gf"][v][test_id]
                cells += [str(t["n"]), cell(test_id, t)]
            lines.append(" & ".join(cells) + r" \\")
    lines += [r"\midrule", r"\multicolumn{5}{@{}l}{\emph{Other arms minus Pure PPO}} \\"]
    for test_id, label in OTHER_ROWS:
        cells = [r"\quad " + label + ", all eight sets"]
        for v in VIEWS:
            t = T[(test_id, v)]
            cells += [str(t["n"]), cell(test_id, t)]
        lines.append(" & ".join(cells) + r" \\")
    cells = [r"\quad " + DISPLAY_NAMES["PRIOR150"] + ", pattern over the eight sets"]
    for v in VIEWS:
        c = chk["views"][v][0]
        cells += [str(T[("GF1", v)]["n"]), rf"\multicolumn{{1}}{{c}}{{correlation {c['rho_bar_other']:.2f}}}"]
    lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}"]

    n_g, n_p = (len(a) for a in T[("GF4", "net")]["arms"])
    n_other = {len(T[(i, "net")]["arms"][0]) for i in ("GF5", "GF6")} | {len(chk["views"]["net"][0]["arms"][2])}
    assert n_g == n_p == len(tg["conventions"]["arms"]["TGI30"]) == 10 and n_other == {5}, (n_g, n_p, n_other)
    note = ("Relative difference: \\% of each instance's all-free cost, averaged over instances. Agents: ten per "
            "training method, five per other arm.")
    lines += [r"\par\smallskip", r"\begin{minipage}{\textwidth}", r"\footnotesize " + note, r"\end{minipage}",
              r"\end{table}"]
    return lines


def write(name_, lines):
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    path = TABLE_DIR / f"{name_}.tex"
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(("\r\n".join(lines) + "\r\n").encode("ascii"))  # CRLF, as the main-text table fragments
    os.replace(tmp, path)
    print("wrote", path)


def main():
    gf, sprov, chk = load()
    check(gf, sprov, chk)
    with open(TG_FIRST, encoding="utf-8") as f:
        tg = json.load(f)
    write("guidance_r1", build(gf, chk, tg))


if __name__ == "__main__":
    main()
