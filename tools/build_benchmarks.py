"""Regenerate public summary from archived CSVs without running models."""
import csv
from pathlib import Path
from statistics import median
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[1]
EXP=ROOT/"experiments"
def load(folder,file):
 with (EXP/folder/file).open() as f:return list(csv.DictReader(f))
def fmt(x,d=2):
 return f"{x:.{d}f}"
def metric(rs,key,factor=1,d=2):
 xs=[float(r[key])*factor for r in rs if r.get(key,"")!=""]
 return "—" if not xs else fmt(median(xs),d)+" ["+fmt(min(xs),d)+", "+fmt(max(xs),d)+"]"
def group(rs,keys):
 out=defaultdict(list)
 for r in rs:out[tuple(r[k] for k in keys)].append(r)
 return out
def write():
 lines=["# Historical benchmark tables","","Generated from recorded experiment CSVs by tools/build_benchmarks.py. Each cell is a seed median [min, max] unless specified. Accuracy and agreement are percentages. Time is microseconds per batch (CPU FP32 in phases 1–5). No fresh timing measurements are made here. See per-phase README for environment and caveats.",""]
 def section(title,rs,keys,metrics):
  lines.extend(["## "+title,"","| "+" | ".join([*keys,"n",*[x[0] for x in metrics]])+" |","| "+" | ".join(["---"]*(len(keys)+1+len(metrics)))+" |"])
  for ks,rr in group(rs,keys).items():
   lines.append("| "+" | ".join([*ks,str(len(rr)),*[metric(rr,col,factor,d) for _,col,factor,d in metrics]])+" |")
  lines.append("")
 rs=load("pilot_digits","results.csv")
 for r in rs:
  r["acc"]=float(r["correct_count"])/float(r["n"]) if r["correct_count"] else ""
  r["agree"]=float(r["agree_count"])/float(r["n"])
 section("Digits pilot — reconstructed and rerun",rs,["method"],[("Accuracy %","acc",100,2),("Agreement %","agree",100,2)])
 section("Depth pilot — one invocation",load("pilot_depth","scores.csv"),["task","method"],[("Train accuracy %","train_accuracy",100,2),("Test accuracy %","test_accuracy",100,2)])
 section("Phase 1 — authoritative audit",load("phase01_recurrent","audited.csv"),["task","method"],[("Accuracy %","accuracy",100,2),("Agreement %","top1",100,2),("Calls","calls",1,2),("Dense MAC","dense_MAC",1,1),("Scalar operations","scalar_ops",1,1),("Parameters","parameters",1,0),("Batch 1 µs","us_b1",1,2),("Batch 128 µs","us_b128",1,2)])
 section("Phase 2 — tables",load("phase02_extraction","results.csv"),["task","method"],[("Accuracy %","accuracy",100,2),("Agreement %","match",100,2),("Calls","loops",1,1),("Stored numbers","floats",1,0),("Batch 1 µs","us1",1,2),("Batch 128 µs","us128",1,2)])
 rs=[]
 with (EXP/"phase02_extraction"/"refine.csv").open() as f:
  for seed,method,err,gt,u1,u128 in csv.reader(f):
   rs.append(dict(seed=seed,method=method,agree=1-int(err)/8192,acc=1-int(gt)/8192,us1=u1,us128=u128))
 section("Phase 2 — exploratory tent interpolation",rs,["method"],[("Accuracy %","acc",100,2),("Agreement %","agree",100,2),("Batch 1 µs","us1",1,2),("Batch 128 µs","us128",1,2)])
 rs=load("phase03_projection","results.csv")
 fair={}
 with (EXP/"phase03_projection"/"fair.csv").open() as f:
  for dim,seed,batch,model,*ts in csv.reader(f): fair[(dim,seed,model,batch)]=median(map(float,ts))
 for r in rs:
  for batch in ("1","128"):
   r["fair"+batch]=fair.get((r["dim"],r["seed"],r["model"],batch),"")
 section("Phase 3 — projected affine operators (matched functional timing)",rs,["dim","model"],[("Rank","rank_selected",1,0),("Accuracy %","accuracy",100,2),("Agreement %","agreement",100,2),("Calls","loops",1,1),("Weight KiB","weight_bytes",1/1024,2),("Batch 1 µs","fair1",1,2),("Batch 128 µs","fair128",1,2)])
 for folder,title,field in [("phase04_nonlinear","Phase 4 — initial-state operator count","experts"),("phase05_dynamic_routing","Phase 5 — route switching and composition","method")]:
  rs=load(folder,"results.csv")
  section(title,rs,["task",field],[("Accuracy %","accuracy",100,2),("Agreement %","agreement",100,2),("Weight KiB","bytes",1/1024,2),("Peak visible tensors, B1 (B)","work1",1,0),("Peak visible tensors, B128 (KiB)","work128",1/1024,2),("Batch 1 µs","us1",1,2),("Batch 128 µs","us128",1,2)])
 lines.extend(["## Interpretation","","Timing records include original implementation overhead and exclude offline extraction/compilation. The Phase 3 table prefers fair.csv. A dash denotes unrecorded matched-API timing. Measured tensor peaks omit allocator/backend workspaces and RSS. Across phases, datasets, architectures and measurement conditions vary. Paired comparisons within a phase are the meaningful ones.",""])
 (ROOT/"docs/BENCHMARKS.md").write_text("\n".join(lines))
if __name__=="__main__":write()
