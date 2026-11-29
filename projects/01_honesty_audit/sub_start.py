import sys, os
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "common"), os.path.dirname(os.path.abspath(__file__))]
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # outputs are written next to this script

import sys,os
exec(open('audit_core.py').read().split('START="2000-04-01"')[0])
for st in ("2005-01-01","2010-01-01","2016-01-01","2020-01-01"):
    q=simulate(P,hold("QQQ"),st); c=simulate(P,volman(),st); c25=simulate(P,volman(target=0.25),st)
    print(f"from {st}: QQQ DCA {q['end']:,.0f} dd {q['dd']:.0%} | core t20 {c['end']:,.0f} ({c['end']/q['end']-1:+.1%}) dd {c['dd']:.0%} | t25 {c25['end']/q['end']-1:+.1%}",flush=True)
