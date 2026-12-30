"""Validate historical prediction arrays, reported metrics, and import hashes."""
from pathlib import Path
import csv, hashlib, json
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"

SPECS = [
 ("phase01_recurrent","audited.csv","test_predictions.npz","task","method","target","top1",lambda r:f"{r['task']}_{r['seed']}_","teacher"),
 ("phase02_extraction","results.csv","outputs.npz","task","method","labels","match",lambda r:f"{r['task']}{r['seed']}_","teacher"),
 ("phase03_projection","results.csv","predictions.npz","dim","model","labels","agreement",lambda r:f"{r['dim']}_{r['seed']}_","teacher"),
 ("phase04_nonlinear","results.csv","predictions.npz","task","experts","label","agreement",lambda r:f"{r['task']}{r['seed']}_","0"),
 ("phase05_dynamic_routing","results.csv","pred.npz","task","method","label","agreement",lambda r:f"{r['task']}{r['seed']}_","teacher"),
]
def check():
 manifest = json.loads((ROOT/"docs/ARTIFACT_MANIFEST.json").read_text())
 for item in manifest["files"]:
    f = ROOT/item["path"]
    data = f.read_bytes()
    assert len(data)==item["bytes"] and hashlib.sha256(data).hexdigest()==item["sha256"], item["path"]
 print(f"Validated {len(manifest['files'])} archived/reconstructed files (SHA-256).")
 total=0
 for folder,cf,nf,task,method,label,agree,key,teacher in SPECS:
    count=0
    with (EXP/folder/cf).open() as f, np.load(EXP/folder/nf,allow_pickle=False) as p:
      for r in csv.DictReader(f):
        k=key(r); y=p[k+label]; out=p[k+r[method]]; ref=p[k+teacher]
        assert out.shape==ref.shape==y.shape, (folder,k,r[method])
        assert abs((out==y).mean()-float(r["accuracy"]))<1e-6,(folder,k,r[method],"accuracy")
        assert abs((out==ref).mean()-float(r[agree]))<1e-6,(folder,k,r[method],"agreement")
        count+=1
      if folder=="phase03_projection":
        assert all(np.array_equal(p[k],p[k.removesuffix("jump")+"step"]) for k in p.files if k.endswith("_jump"))
      if folder=="phase05_dynamic_routing":
        assert all(np.array_equal(p[k],p[k.removesuffix("jump")+"seq"]) for k in p.files if k.endswith("_jump"))
    print(f"{folder}: {count} metric rows validated.")
    total+=count
 print(f"Validated {total} metric rows. No retraining or GPU claims.")
if __name__=="__main__": check()
