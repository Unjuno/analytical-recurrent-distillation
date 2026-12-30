from .model import build
from pathlib import Path
import torch, sys

root = Path(sys.argv[1])
root.mkdir(parents=True)
for task in ("digits", "shell", "spiral"):
    for s in range(101, 106):
        print(task, s, flush=True)
        torch.save(build(task, s), root / f"{task}-{s}.pt")
