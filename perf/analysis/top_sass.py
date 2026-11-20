import os
import sys
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'stalls.py')).read().split("R=[")[0])
def num(x):
  try: return float(x)
  except: return 0.0
data=load(sys.argv[1]); n=int(sys.argv[2]) if len(sys.argv)>2 else 25
LS=sum(num(d.get('stall_long_sb',0)) for *_,d in data)
idx={a:i for i,(_,_,_,a,_,_) in enumerate(data)}
top=sorted(range(len(data)),key=lambda i:-num(data[i][5].get('stall_long_sb',0)))[:n]
for i in sorted(top):
  fl,ln,s,a,sass,d=data[i]
  print(f"{a[-5:]} {100*num(d.get('stall_long_sb',0))/LS:5.1f}%  inst {num(d.get('Instructions Executed',0))/1e6:5.1f}M  {sass[:44]:44} {fl[:16]}:{ln} {s[:50]}")
