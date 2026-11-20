import os
import sys,re,collections
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'stalls.py')).read().split("R=[")[0])
def num(x):
  try: return float(x)
  except: return 0.0
R=['stall_long_sb','stall_wait','stall_short_sb','stall_branch_resolving','stall_math','stall_not_selected','stall_selected','stall_lg','stall_mio','stall_dispatch','stall_no_inst']
def cat(lines):
  t=' '.join(lines)
  if re.search(r'fmaf\(L|fmaf\(H|tin <= tout|const float tin|const float tout|cswap|dd\[',t): return 'box test (node data)'
  if re.search(r'intersectMT|cross\(|dot\(|tv = o|V0|_define_operator|vec.h:|u\+v|det|return \(det|bary|bestPrim = |tmax = t;|__ldg\(tp',t): return 'triangle test (leaf data)'
  if re.search(r'ent\.y|--sp|s_my\[sp|l_ent\[sp',t): return 'stack pop'
  if re.search(r'top\[-|make_uint2|sp \+= np|np = |v1 =',t): return 'stack push'
  if re.search(r'slab|adminOf|loadAdmin|aFirst|hA|hB|xfm|instanceRecords|tlas|countOf|offsetOf|AffineSpace',t): return 'TLAS / instance'
  if re.search(r'prefetch',t): return 'prefetch'
  return 'other'
def run(f):
  data=load(f); per=collections.OrderedDict()
  for fl,ln,s,a,sass,d in data:
    if a not in per: per[a]=[[],d,sass]
    per[a][0].append(f'{fl}:{s}')
  C=collections.defaultdict(collections.Counter)
  for a,(ls,d,sass) in per.items():
    c=cat(ls)
    for k in R: C[c][k]+=num(d.get(k,0))
    C[c]['inst']+=num(d.get('Instructions Executed',0))
  T=sum(sum(C[c][k] for k in R) for c in C); LS=sum(C[c]['stall_long_sb'] for c in C); I=sum(C[c]['inst'] for c in C)
  return C,T,LS,I
fs=sys.argv[1:]; res=[run(f) for f in fs]
cats=sorted(set(c for C,*_ in res for c in C),key=lambda c:-res[0][0][c]['stall_long_sb'])
print(f"{'category':28}"+''.join(f"{f.split('.')[0][:12]:>40}" for f in fs))
print(f"{'':28}"+''.join(f"{'long_sb% / all-stall% / inst M':>40}" for f in fs))
for c in cats:
  row=f'{c:28}'
  for C,T,LS,I in res:
    row+=f"{100*C[c]['stall_long_sb']/LS:14.1f}{100*sum(C[c][k] for k in R)/T:12.1f}{C[c]['inst']/1e6:14.1f}"
  print(row)
for (C,T,LS,I),f in zip(res,fs): print(f'{f}: total samples {T:.0f}, long_sb {100*LS/T:.1f}% of samples, inst {I/1e6:.0f}M')
