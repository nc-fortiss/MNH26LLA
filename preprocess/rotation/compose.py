"""Append the arbitrary-angle extension to the base, under one labelling rule.

    python -m preprocess.rotation.compose --rule strict      # or --rule soft75

Writes <rotation>/combined/base_<rule>/{train,val}/: train = base rows, then extension rows;
val = the base's val. Train-ready:
    LANDING_CACHE=/work/.cache/landing/rotation/combined/base_strict python train.py --augment none
"""
import argparse
import json
import shutil

import numpy as np

from . import rotate
from ._common import BASE_DIR, COMBINED_DIR, EXT_DIR, open_out, write_meta

CHUNK = 1024


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rule", choices=sorted(rotate.RULES), required=True)
    args = ap.parse_args()

    for p in (BASE_DIR / "train" / "x.npy", BASE_DIR / "val" / "x.npy", EXT_DIR / "x.npy", EXT_DIR / args.rule / "y.npy"):
        if not p.exists():
            raise SystemExit(f"missing {p} - run build_base / build_extension first")
    base_meta = json.loads((BASE_DIR / "meta.json").read_text())
    ext_meta = json.loads((EXT_DIR / "meta.json").read_text())
    if base_meta["original_crops"] != ext_meta["original_crops"]:
        raise SystemExit("base and extension were built from different training sets")

    parts = [(BASE_DIR / "train" / "x.npy", BASE_DIR / "train" / "y.npy", BASE_DIR / "train" / "valid.npy"),
             (EXT_DIR / "x.npy", EXT_DIR / args.rule / "y.npy", EXT_DIR / args.rule / "valid.npy")]
    xs = [np.load(p[0], mmap_mode="r") for p in parts]
    ys = [np.load(p[1]) for p in parts]
    vs = [np.load(p[2]) for p in parts]
    if any(len(x) != len(y) or len(y) != len(v) for x, y, v in zip(xs, ys, vs)):
        raise SystemExit("x / y / valid row counts differ")

    out = COMBINED_DIR / f"base_{args.rule}"
    total = sum(len(x) for x in xs)
    print(f"out: {out}\nbase {len(xs[0])} + extension {len(xs[1])} = {total} train crops")
    x_out = open_out(out / "train" / "x.npy", total, xs[0].shape[1])
    s = 0
    for x in xs:
        for a in range(0, len(x), CHUNK):
            b = min(a + CHUNK, len(x))
            x_out[s + a:s + b] = x[a:b]
        s += len(x)
    x_out.flush()
    y, v = np.concatenate(ys), np.concatenate(vs)
    np.save(out / "train" / "y.npy", y)
    np.save(out / "train" / "valid.npy", v)
    shutil.copytree(BASE_DIR / "val", out / "val", dirs_exist_ok=True)

    write_meta(out / "meta.json", {
        "what": f"base + arbitrary-angle extension, {args.rule} rule",
        "rule": args.rule, "min_agreement": rotate.RULES[args.rule],
        "train_crops": total, "base_rows": [0, len(xs[0])], "extension_rows": [len(xs[0]), total],
        "landable_share_of_kept": float(y[v > 0].mean()), "valid_share": float(v.mean()),
    })


if __name__ == "__main__":
    main()
