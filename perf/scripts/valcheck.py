"""valcheck.py NEW.txt [OLD.txt]: pass/fail per check (|mean signed| <= 0.05/255,
worst 16x16 block <= 4.83/255 independent-noise floor) and time/image vs OLD"""
import re,sys
def parse(fn):
    d={}
    for l in open(fn):
        m=re.match(r'(\S+) (\S+) ms=([\d.]+) \(pre ([\d.]+), legacy ([\d.]+)\) \| vs legacy: signed ([-+\d.]+); worst 16x16-block mean ([\d.]+)/255',l)
        if m: d[(m[1],m[2])]=dict(ms=float(m[3]),pre=float(m[4]),signed=float(m[6]),block=float(m[7]))
    return d
new=parse(sys.argv[1]); old=parse(sys.argv[2]) if len(sys.argv)>2 else {}
npass=0
for k,v in new.items():
    ok=abs(v['signed'])<=0.05 and v['block']<=4.83; npass+=ok
    o=old.get(k)
    extra=f" | was {o['ms']:7.3f} ms ({100*(v['ms']/o['ms']-1):+5.1f}%), block {o['block']:.2f}" if o else ""
    print(f"{'PASS' if ok else 'FAIL'} {k[0]:11s} {k[1]:9s} {v['ms']:7.3f} ms  signed {v['signed']:+.3f} block {v['block']:.2f}{extra}")
print(f"{npass}/{len(new)} pass")
