"""
Rebuild the case-study targets of revision 1 from the raw files in
data/case_study/raw/ (see raw/PROVENANCE.md for the sources and hashes).

    python -m case_study.extract_cdc_data

Reads the files as data, with the standard library only:
  raw/cdc_fluvaxview/vh55-3he6_US_2022-23.csv   coverage by month and age (CDC, data.cdc.gov vh55-3he6)
  raw/cdc_burden/flu-disease-burden-past-season-estimates.csv   burden by age (CDC)
  raw/census/nc-est2023-agesex-res.csv   resident population by single year of age (Census)

Writes data/case_study/derived/:
  coverage_by_month.csv   end-of-month coverage (%) with 95% CI for the five model groups
  coverage_rates.csv      observed daily vaccination rate among the unvaccinated, October and November
  burden_2022_23.csv      population, illnesses, deaths, shares, illnesses per person, deaths per illness
  census_weights.csv      weight of ages 5-12 inside 5-17; share of 0-4 year-olds aged 6 months or more

Then checks (i) the rebuilt 6 mo-17 y and >=18 y coverage against the published
rows (within 0.2 and 0.5 pp at the ends of September, October and November, the
months the instance uses) and (ii) that the values hard-coded in the _r1
functions of case_study.data_sources equal the rebuilt ones. Exits 1 on a mismatch.
"""

import csv
import math
import sys
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "case_study"
RAW = DATA_DIR / "raw"
DERIVED = DATA_DIR / "derived"

GROUPS = ["0-4", "5-17", "18-49", "50-64", "65+"]
MONTHS = [7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5]          # season order; month m = cumulative to end of m
DAY_AT_MONTH_END = {7: -61, 8: -30, 9: 0, 10: 31, 11: 61, 12: 92, 1: 123, 2: 151, 3: 182, 4: 212, 5: 243}
COVERAGE_ROWS = {"0-4": "6 Months - 4 Years", "5-12": "5-12 Years", "13-17": "13-17 Years",
                 "18-49": "18-49 Years", "50-64": "50-64 Years", "65+": ">=65 Years",
                 "6mo-17": "6 Months - 17 Years", "18+": ">=18 Years"}
BURDEN_ROWS = {"0-4": "0-4 yrs", "5-17": "5-17 yrs", "18-49": "18-49 yrs",
               "50-64": "50-64 yrs", "65+": "65+ yrs", "All": "All Ages"}


def census_population_2022():
    """Resident population on 1 July 2022 by single year of age (100 = 100+), both sexes."""
    pop = {}
    with open(RAW / "census" / "nc-est2023-agesex-res.csv", newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["SEX"] == "0" and int(r["AGE"]) <= 100:
                pop[int(r["AGE"])] = int(r["POPESTIMATE2022"])
    assert sorted(pop) == list(range(101))
    return pop


def census_weights():
    """Weight of ages 5-12 inside 5-17, and share of 0-4 year-olds aged 6 months or more
    (births spread evenly over the year, so half of age 0 is under 6 months)."""
    p = census_population_2022()
    s = lambda a, b: sum(p[x] for x in range(a, b + 1))
    return {"w_5_12_in_5_17": s(5, 12) / s(5, 17),
            "share_0_4_aged_6mo_plus": (0.5 * p[0] + s(1, 4)) / s(0, 4),
            "pop_6mo_4": 0.5 * p[0] + s(1, 4), "pop_5_12": s(5, 12), "pop_13_17": s(13, 17),
            "pop_18_49": s(18, 49), "pop_50_64": s(50, 64), "pop_65_plus": s(65, 100)}


def _ci(text):
    lo, hi = text.split(" to ")
    return float(lo), float(hi)


def published_coverage():
    """{row key: {month: (estimate, lower, upper)}} for the rows used, United States 2022-23."""
    by_dim = {v: k for k, v in COVERAGE_ROWS.items()}
    out = {k: {} for k in COVERAGE_ROWS}
    with open(RAW / "cdc_fluvaxview" / "vh55-3he6_US_2022-23.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["dimension_type"] != "Age" or r["dimension"] not in by_dim:
                continue
            assert r["geography"] == "United States" and r["year_season"] == "2022-23"
            assert r["vaccine"] == "Seasonal Influenza"
            lo, hi = _ci(r["_95_ci"])
            out[by_dim[r["dimension"]]][int(r["month"])] = (float(r["coverage_estimate"]), lo, hi)
    for k, rows in out.items():
        assert sorted(rows) == sorted(MONTHS), (k, sorted(rows))
    return out


def coverage_by_group():
    """End-of-month coverage (%) and 95% CI for the five model groups. 5-17 is the
    Census-weighted mean of 5-12 and 13-17; its interval combines the two half-widths
    as independent errors: sqrt((w h_a)^2 + ((1-w) h_b)^2) on each side."""
    pub = published_coverage()
    w = census_weights()["w_5_12_in_5_17"]
    table = {}
    for g in GROUPS:
        table[g] = {}
        for m in MONTHS:
            if g == "5-17":
                (ca, la, ua), (cb, lb, ub) = pub["5-12"][m], pub["13-17"][m]
                c = w * ca + (1 - w) * cb
                lo = c - math.hypot(w * (ca - la), (1 - w) * (cb - lb))
                hi = c + math.hypot(w * (ua - ca), (1 - w) * (ub - cb))
                table[g][m] = (c, lo, hi)
            else:
                table[g][m] = pub[g][m]
    return table


def check_aggregates(tol_children=0.2, tol_adults=0.5, months=(9, 10, 11)):
    """Rebuild 6 mo-17 y and >=18 y from the age rows with Census weights and compare
    them with the published aggregate rows. The tolerances apply to the months the
    instance uses (end of September, October, November). Returns the largest gaps (pp)
    in those months and over the whole season."""
    pub = published_coverage()
    cw = census_weights()
    kids = [("0-4", cw["pop_6mo_4"]), ("5-12", cw["pop_5_12"]), ("13-17", cw["pop_13_17"])]
    adults = [("18-49", cw["pop_18_49"]), ("50-64", cw["pop_50_64"]), ("65+", cw["pop_65_plus"])]
    gaps = {}
    for name, parts, tol in (("6mo-17", kids, tol_children), ("18+", adults, tol_adults)):
        tot = sum(n for _, n in parts)
        gap = {m: abs(sum(n * pub[g][m][0] for g, n in parts) / tot - pub[name][m][0]) for m in MONTHS}
        used = max(gap[m] for m in months)
        assert used <= tol, f"rebuilt {name} coverage differs from the published row by {used:.2f} pp"
        gaps[name] = (used, max(gap.values()))
    return gaps


def monthly_rates(table=None):
    """Observed daily vaccination rate among the unvaccinated in October and November:
    h = -ln[(1 - c_m) / (1 - c_{m-1})] / days."""
    table = table or coverage_by_group()
    out = {}
    for g in GROUPS:
        c = {m: table[g][m][0] / 100.0 for m in (9, 10, 11)}
        out[g] = {"oct": -math.log((1 - c[10]) / (1 - c[9])) / 31,
                  "nov": -math.log((1 - c[11]) / (1 - c[10])) / 30}
    return out


def burden_2022_23():
    """2022-2023 rows of the CDC past-season burden file, with derived shares and ratios."""
    rows = {}
    with open(RAW / "cdc_burden" / "flu-disease-burden-past-season-estimates.csv", newline="",
              encoding="utf-8-sig") as f:
        by_age = {v: k for k, v in BURDEN_ROWS.items()}
        for r in csv.DictReader(f):
            if r["Flu Season"] == "2022-2023":
                rows[by_age[r["Age Group"]]] = {"population": int(r["Population"]),
                                                "illnesses": int(r["Symptomatic Illnesses"]),
                                                "deaths": int(r["Deaths"])}
    assert sorted(rows) == sorted(BURDEN_ROWS)
    tot = rows["All"]
    for key in ("population", "illnesses", "deaths"):
        assert sum(rows[g][key] for g in GROUPS) == tot[key], key
    for g in GROUPS:
        r = rows[g]
        r["pop_share"] = r["population"] / tot["population"]
        r["case_share"] = r["illnesses"] / tot["illnesses"]
        r["illnesses_per_person"] = r["illnesses"] / r["population"]
        r["deaths_per_illness"] = r["deaths"] / r["illnesses"]
    return rows


def _write(name, header, rows):
    DERIVED.mkdir(parents=True, exist_ok=True)
    with open(DERIVED / name, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(header)
        wr.writerows(rows)


def check_data_sources(table, burden, cw):
    """The values hard-coded in data_sources (_r1) must equal the rebuilt ones."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from case_study import data_sources as ds
    problems = []
    if abs(ds.CENSUS_W_5_12_IN_5_17_R1 - cw["w_5_12_in_5_17"]) > 5e-7:
        problems.append("Census weight of 5-12 in 5-17")
    cov = ds.coverage_end_of_month_r1()
    for m in cov:
        for i, g in enumerate(GROUPS):
            if any(abs(a - b / 100.0) > 1e-6 for a, b in zip(cov[m][:, i], table[g][m])):
                problems.append(f"coverage {g} month {m}")
    b = ds.burden_2022_23_r1()
    for i, g in enumerate(GROUPS):
        for key in ("population", "illnesses", "deaths"):
            if int(b[key][i]) != burden[g][key]:
                problems.append(f"burden {key} {g}")
    if problems:
        raise SystemExit("data_sources differs from the raw files: " + "; ".join(problems))


def main():
    cw = census_weights()
    gaps = check_aggregates()
    table = coverage_by_group()
    rates = monthly_rates(table)
    burden = burden_2022_23()
    _write("census_weights.csv", ["quantity", "value"],
           [[k, f"{v:.6f}" if isinstance(v, float) and v < 1 else v] for k, v in cw.items()])
    _write("coverage_by_month.csv",
           ["group", "month", "day_since_1_oct_2022", "coverage_pct", "ci_lower_pct", "ci_upper_pct"],
           [[g, m, DAY_AT_MONTH_END[m]] + [f"{x:.4f}" for x in table[g][m]] for g in GROUPS for m in MONTHS])
    _write("coverage_rates.csv", ["group", "rate_oct_per_day", "rate_nov_per_day", "nov_over_oct"],
           [[g, f"{rates[g]['oct']:.6f}", f"{rates[g]['nov']:.6f}", f"{rates[g]['nov'] / rates[g]['oct']:.4f}"]
            for g in GROUPS])
    _write("burden_2022_23.csv",
           ["group", "population", "illnesses", "deaths", "pop_share", "case_share",
            "illnesses_per_person", "deaths_per_illness"],
           [[g, burden[g]["population"], burden[g]["illnesses"], burden[g]["deaths"],
             f"{burden[g]['pop_share']:.6f}", f"{burden[g]['case_share']:.6f}",
             f"{burden[g]['illnesses_per_person']:.6f}", f"{burden[g]['deaths_per_illness']:.6e}"]
            for g in GROUPS])
    tvd = 0.5 * sum(abs(burden[g]["pop_share"] - burden[g]["case_share"]) for g in GROUPS)
    print(f"Census weight of 5-12 in 5-17: {cw['w_5_12_in_5_17']:.4f}; "
          f"share of 0-4 aged 6 months or more: {cw['share_0_4_aged_6mo_plus']:.3f}")
    print("aggregate checks, Sep-Nov (whole season): "
          f"6 mo-17 y within {gaps['6mo-17'][0]:.2f} ({gaps['6mo-17'][1]:.2f}) pp, "
          f">=18 y within {gaps['18+'][0]:.2f} ({gaps['18+'][1]:.2f}) pp")
    print(f"TVD between population shares and case shares: {100 * tvd:.1f} pp")
    check_data_sources(table, burden, cw)
    print(f"derived tables written to {DERIVED}; data_sources _r1 values match")


if __name__ == "__main__":
    main()
