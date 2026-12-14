"""
Number formatting and fragment writing for the revision-1 supplement tables. Each tab_S*_r1.py script formats the stored outputs with these helpers
and writes an \\input-ready float to exhibits/tables/<name>.tex.
"""

import json
import math
import os
import re

from figure_utils import REPO
from revision1.settings import EVAL_DIR

TABLE_DIR = REPO / "exhibits" / "tables"
SUMMARY = EVAL_DIR / "summary"
STATS = EVAL_DIR / "stats"

MINUS = "$-$"


def num(x, dec=0):
    """Number with thousands separators and a typeset minus sign ('--' for a missing value). A negative
    value keeps its sign when it rounds to zero, so that an interval bound below zero reads as such."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    s = f"{abs(x):,.{dec}f}"
    return (MINUS + s) if x < 0 else s


def ci(lo, hi, dec=0):
    return f"[{num(lo, dec)}, {num(hi, dec)}]"


def val_ci(x, lo, hi, dec=0):
    return f"{num(x, dec)} {ci(lo, hi, dec)}"


def pval(p):
    """Two significant digits, no exponent; values below 1e-4 print as <10^-4 (the smallest p of 10,000
    permutations, 1/10,001, prints as 0.000100)."""
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "--"
    if p < 0.99e-4:
        return "$<10^{-4}$"
    if p >= 0.995:
        return "1.00"
    dec = max(2, 1 - math.floor(math.log10(p)))
    return f"{p:.{dec}f}"


def p_pair(p_bonf, p_holm):
    """Bonferroni-adjusted p with the Holm-adjusted p in parentheses."""
    return f"{pval(p_bonf)} ({pval(p_holm)})"


def tex_name(key, h10_suffix=False):
    """Display name from figure_utils.DISPLAY_NAMES, with 'H = n' set as math. h10_suffix adds
    ' (H = 10)' to the H = 10 heuristic, for exhibits that also show the H = 30 heuristic."""
    from figure_utils import display
    name = display(key)
    if h10_suffix and key == "network_heuristic":
        name += " (H = 10)"
    return re.sub(r"H = (\d+)", r"$H=\1$", name)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# Formats added after the G3 check (2026-12-10). The functions above keep their old behaviour, because the
# tables of other sections import them; the S1-S7 tables use the functions below.

def pfs(p):
    """p-value in the printed form: two significant digits from 0.001 up
    ('1.0' at the cap), scientific notation in math mode below 0.001."""
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "--"
    if p >= 0.001:
        r = float(f"{p:.2g}")
        return f"{r:.{max(0, -int(math.floor(math.log10(r))) + 1)}f}"
    m, e = f"{p:.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def pfs_pair(p_bonf, p_holm):
    """Bonferroni-adjusted p with the Holm-adjusted p in parentheses, both in the printed form."""
    return f"{pfs(p_bonf)} ({pfs(p_holm)})"


def numz(x, dec=0, bound=False):
    """As num, but a value that rounds to zero prints as an unsigned zero ('0', '0.0'). An interval bound
    (bound=True) that rounds to zero but is not zero gets up to two more decimals instead, so that its
    sign shows."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    if round(x, dec) != 0:
        return num(x, dec)
    if bound:
        for d in (dec + 1, dec + 2):
            if round(x, d) != 0:
                return num(x, d)
    return f"{0:.{dec}f}"


def ciz(lo, hi, dec=0):
    return f"[{numz(lo, dec, True)}, {numz(hi, dec, True)}]"


def write_fragment(name, text):
    """Write tables/<name>.tex atomically (LF line endings) and print its path."""
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    out = TABLE_DIR / f"{name}.tex"
    tmp = out.with_suffix(".tex.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text.rstrip("\n") + "\n")
    os.replace(tmp, out)
    print(f"  table: {out.relative_to(REPO)}")


# Formats added in the residual round. The functions above keep their
# behaviour, because the tables of other sections import them; the S1-S7 tables use the functions below.

NOISE = 1e-9   # a value of smaller magnitude is float noise around an exact zero


def numg(x, dec=0, bound=False):
    """As numz, with the bound rule: an interval
    bound that is not zero but rounds to zero gets up to three more decimals, so that its sign shows (past
    that it keeps its sign); a bound below NOISE in magnitude is an exact zero. Use bound=False for the
    bounds of a quantity that cannot be negative: they have no sign to show."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    if round(x, dec) != 0:
        return num(x, dec)
    if bound and abs(x) >= NOISE:
        for d in range(dec + 1, dec + 4):
            if round(x, d) != 0:
                return num(x, d)
        return (MINUS if x < 0 else "") + f"{0:.{dec}f}"
    return f"{0:.{dec}f}"


def cig(lo, hi, dec=0):
    return f"[{numg(lo, dec, True)}, {numg(hi, dec, True)}]"


def bound_kind(x, dec=0):
    """'extra' for an interval bound that prints with more decimals under numg, 'zero' for a bound that
    prints as an exact zero, None otherwise; the tables use it to write the matching sentence of the note."""
    if x is None or (isinstance(x, float) and math.isnan(x)) or round(x, dec) != 0:
        return None
    return "extra" if abs(x) >= NOISE else "zero"
