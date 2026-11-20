import csv,sys,collections
def load(f):
  rows=list(csv.reader(open(f))); cur=None; hdr=None; out=[]
  for r in rows:
    if not r: continue
    if r[0]=='File Path': cur=r[1].split('/')[-1]; continue
    if r[0]=='Function Name': continue
    if r[0]=='Line No': hdr=r; continue
    if hdr and len(r)>5 and r[0].isdigit():
      curln=(int(r[0]),r[1].strip()); continue
    if hdr and len(r)>5 and r[2].startswith('0x'):
      d={hdr[i]:r[i] for i in range(4,len(hdr)) if i<len(r)}
      out.append((cur,curln[0],curln[1],r[2],r[3].strip(),d))
  return out
def num(x):
  try: return float(x)
  except: return 0.0
R=['stall_long_sb','stall_wait','stall_short_sb','stall_branch_resolving','stall_math','stall_not_selected','stall_selected','stall_lg','stall_mio','stall_dispatch','stall_no_inst']
f=sys.argv[1]; data=load(f)
tot=collections.Counter(); byline=collections.defaultdict(collections.Counter); src={}
for fl,ln,s,addr,sass,d in data:
  for k in R: v=num(d.get(k,0)); tot[k]+=v; byline[(fl,ln)][k]+=v
  byline[(fl,ln)]['inst']+=num(d.get('Instructions Executed',0)); src[(fl,ln)]=s
T=sum(tot[k] for k in R)
print(f'{f}: samples {T:.0f}; ' + ', '.join(f'{k[6:]} {100*tot[k]/T:.1f}%' for k in R if tot[k]/T>0.01))
LS=tot['stall_long_sb']
print(f'top lines by long_sb (share of all long_sb samples):')
for k,c in sorted(byline.items(),key=lambda kv:-kv[1]['stall_long_sb'])[:int(sys.argv[2]) if len(sys.argv)>2 else 14]:
  print(f"  {100*c['stall_long_sb']/LS:5.1f}%  all-stall {100*sum(c[x] for x in R)/T:5.1f}%  inst {c['inst']/1e6:6.1f}M  {k[0][:18]}:{k[1]:<4} {src[k][:80]}")
