"""Measure how ShapeNetP2M training renders frame the object.
PYTHONPATH=. python ml/calibrate_framing.py --data-root DATA --out ml/assets/framing.json"""
import argparse
import json
import random
import numpy as np
from skimage import io

CATS = {"02691156": "airplane", "02958343": "car", "03001627": "chair"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--list", default="train_subset.txt")
    ap.add_argument("--per-cat", type=int, default=300)
    ap.add_argument("--out", default="ml/assets/framing.json")
    a = ap.parse_args()
    rows = [l.strip() for l in open(f"{a.data_root}/{a.list}") if l.strip()]
    rows = [r[5:] if r.startswith("Data/") else r for r in rows]
    pooled = {"fraction": [], "dx": [], "dy": []}
    per_cat = {}
    for cid, name in CATS.items():
        sel = [r for r in rows if f"/{cid}/" in r]
        random.Random(0).shuffle(sel)
        vals = {"fraction": [], "dx": [], "dy": []}
        for r in sel[:a.per_cat]:
            im = io.imread(f"{a.data_root}/{r}".replace(".dat", ".png"))
            ys, xs = np.where(im[..., 3] > 127)
            H, W = im.shape[:2]
            h, w = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
            vals["fraction"].append(max(h, w) / max(H, W))
            vals["dx"].append((xs.min() + xs.max()) / 2 / W - 0.5)
            vals["dy"].append((ys.min() + ys.max()) / 2 / H - 0.5)
        per_cat[name] = {k: float(np.median(v)) for k, v in vals.items()} | {"n": len(vals["fraction"])}
        for k in pooled:
            pooled[k] += vals[k]
    out = {k: float(np.median(v)) for k, v in pooled.items()}
    out["fraction_p10_p90"] = [float(np.percentile(pooled["fraction"], 10)), float(np.percentile(pooled["fraction"], 90))]
    out["per_category"] = per_cat
    json.dump(out, open(a.out, "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
