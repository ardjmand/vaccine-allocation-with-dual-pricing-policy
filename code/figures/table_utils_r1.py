"""
Helpers for the revision-1 table scripts (tab_*_r1.py): input folders, LaTeX number formats and the
writer of an \\input-ready table fragment.

Fragments go to exhibits/tables/<name>.tex with CRLF line ends, as the manuscript files
use. Each fragment holds the whole float. Numbers are always formatted here from the stored outputs;
no script types a number by hand.
"""

import json
import math
import re
from pathlib import Path

from figures.figure_utils import REPO, REV_EVAL_DIR, display

TABLE_DIR = REPO / "exhibits" / "tables"
SUMMARY_DIR = REV_EVAL_DIR / "summary"
GUIDANCE_DIR = REV_EVAL_DIR / "guidance"     # frozen record: read only
PENDING = "[RESULT: pending]"                 # a cell whose result is missing; a finished table holds none


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def tex_name(key_or_text, is_key=True):
    """A display name as LaTeX text: PPO becomes the registered acronym and 'H = 30' becomes $H=30$."""
    s = display(key_or_text) if is_key else key_or_text
    s = re.sub(r"\bPPO\b", r"\\ac{PPO}", s)
    s = re.sub(r"\bH = (\d+)", r"$H=\1$", s)
    return s


def _group(digits):
    return re.sub(r"(\d)(?=(\d{3})+(?!\d))", r"\1{,}", digits)


def num(x, d=0, sign=False):
    """A number in math mode, with {,} as thousands separator and a true minus sign."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    s = f"{abs(x):.{d}f}"
    whole, _, frac = s.partition(".")
    s = _group(whole) + ("." + frac if frac else "")
    if x < 0 and float(s.replace("{,}", "")) != 0:
        s = "-" + s
    elif sign and x > 0:
        s = "+" + s
    return f"${s}$"


def pct(x, d=1, sign=False):
    """A share or ratio x as a percentage (x = 0.123 gives 12.3)."""
    return num(None if x is None else 100 * x, d, sign)


def interval(lo, hi, d=0, scale=1.0):
    if lo is None or hi is None:
        return "--"
    return f"[{num(scale * lo, d)}, {num(scale * hi, d)}]"


def pval(p):
    """p-values: two significant digits, trailing zeros kept (0.090, 1.0); below 0.001 as a power of ten.
    The same rule as the article's tables."""
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "--"
    if p >= 0.001:
        r = float(f"{p:.2g}")
        return f"${r:.{max(0, 1 - math.floor(math.log10(r)))}f}$"
    m, e = f"{p:.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def wlt(w, l, t):
    return f"{int(w)}/{int(l)}/{int(t)}"


def write_table(name, caption, label, body, colspec, note=None, size=r"\footnotesize", resize=False,
                tabcolsep=None, tabularx=False):
    """Write the float to TABLE_DIR/<name>.tex. body: the rows between \\toprule and \\bottomrule.
    tabularx: set the table at \\textwidth with tabularx (colspec then needs an X column)."""
    lines = [r"% Generated table fragment; regenerate it from its script, do not edit by hand.",
             r"\begin{table}[!htbp]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}", size]
    if tabcolsep is not None:
        lines.append(rf"\setlength{{\tabcolsep}}{{{tabcolsep}}}")
    if resize:   # shrink only: a table narrower than the text keeps its size
        lines.append(r"\begin{adjustbox}{max width=\textwidth}")
    env, width = ("tabularx", r"{\textwidth}") if tabularx else ("tabular", "")
    lines += [rf"\begin{{{env}}}{width}{{{colspec}}}", r"\toprule", body.strip("\n"), r"\bottomrule",
              rf"\end{{{env}}}"]
    if resize:
        lines.append(r"\end{adjustbox}")
    if note:
        lines += [r"\par\smallskip", r"\parbox{\textwidth}{\footnotesize " + note + "}"]
    lines.append(r"\end{table}")
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    out = TABLE_DIR / f"{name}.tex"
    out.write_bytes(("\r\n".join(lines) + "\r\n").encode("utf-8"))
    print(f"  table: {out.relative_to(REPO)}")
    return out
