"""Project 01, robustness: does the strategy still beat QQQ DCA from later start dates?
Also shows how much the result depends on the trading delay (days between the month-end signal
and the trade).

Run:     python sub_start.py      (a few minutes)
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "common"), HERE]
os.chdir(HERE)

from audit_core import build_panel
from engine import hold, simulate, volman

P = build_panel()
for st in ("2000-04-01", "2005-01-01", "2010-01-01", "2016-01-01", "2020-01-01"):
    q = simulate(P, hold("QQQ"), st)
    c = simulate(P, volman(), st)
    c25 = simulate(P, volman(target=0.25), st)
    print(
        f"from {st}: QQQ DCA {q['end']:,.0f} max fall {q['dd']:.0%} | core t20 {c['end']:,.0f} "
        f"({c['end'] / q['end'] - 1:+.1%}) max fall {c['dd']:.0%} | core t25 {c25['end'] / q['end'] - 1:+.1%}",
        flush=True,
    )

print("\nTrading delay after the month-end signal (from 2000-04):")
for delay in (0, 1, 2, 3, 5, 10):
    q = simulate(P, hold("QQQ"), "2000-04-01", delay=delay)
    c = simulate(P, volman(), "2000-04-01", delay=delay)
    label = "same close (not achievable)" if delay == 0 else f"{delay} trading day(s) later"
    print(
        f"  {label:30} core vs QQQ DCA {c['end'] / q['end'] - 1:+.1%}   CAGR {c['cagr']:.1%}   max fall {c['dd']:.0%}",
        flush=True,
    )
