"""Match local arrays to the official archive by image bytes: python audit.py pathmnist.npz"""
import json
import sys
import numpy as np
from src.data import data_fingerprint, load_arrays, splits

def keys(x):
    return [i.tobytes() for i in x]

a, s = load_arrays(), splits()
pool, test, train, val = map(keys, (a["X_train"], a["X_test"], s["train"][0], s["val"][0]))
with np.load(sys.argv[1], allow_pickle=False) as z:
    official = {k: set(keys(z[f"{k}_images"])) for k in ("train", "val", "test")}
res = {"data_hash": data_fingerprint()}
for name, rows in (("train_pool", pool), ("test", test)):
    res[name] = {k: sum(r in v for r in rows) for k, v in official.items()}
    res[name]["unmatched"] = sum(not any(r in v for v in official.values()) for r in rows)
res["shared_images"] = {"train_pool_vs_test": len(set(pool) & set(test)), "train_vs_val": len(set(train) & set(val))}
print(json.dumps(res, indent=2))
