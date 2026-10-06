"""Extension: arbitrary-angle crops (Type B), labelled under both rules from the same images.

    python -m preprocess.rotation.build_extension --versions 2    # from the MNH26LLA folder

Writes <rotation>/ext_arbitrary/x.npy with versions x 5972 crops (row c*5972 + i = version c of
crop i) plus strict/{y,valid}.npy and soft75/{y,valid}.npy. Not train-ready on its own: use
compose.py to append it to the base.
"""
import argparse
import time

import numpy as np
import pandas as pd

from . import frames, rotate
from ._common import DATA_DIR, EXT_DIR, open_out, to_uint8, write_meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--versions", type=int, default=2, help="random-angle versions of every crop")
    ap.add_argument("--jitter", type=float, default=32.0, help="random shift of crop centres, pixels")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    src = DATA_DIR / "train"
    X = np.load(src / "X.npy", mmap_mode="r")
    clear, valid = np.load(src / "clear.npy"), np.load(src / "valid.npy")
    nf = frames.n_frames(pd.read_csv(src / "index.csv"))
    n, total = 4 * nf, args.versions * 4 * nf
    print(f"source: {src}\nout:    {EXT_DIR}\n{n} crops x {args.versions} versions = {total} crops")

    x = open_out(EXT_DIR / "x.npy", total, frames.CROP)
    labels = {name: (np.empty((total, frames.CROP_CELLS, frames.CROP_CELLS), np.uint8),
                     np.empty((total, frames.CROP_CELLS, frames.CROP_CELLS), np.uint8)) for name in rotate.RULES}
    angle, flip, center = np.empty(total), np.empty(total, bool), np.empty((total, 2))

    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    for f in range(nf):
        frame = frames.assemble_image(X, f)
        clear_grid, valid_grid = frames.assemble_grid(clear, f), frames.assemble_grid(valid, f)
        rows, crops = [], []
        for c in range(args.versions):
            for q in range(4):
                row = c * n + 4 * f + q
                angle[row], flip[row] = rng.uniform(0, 360), rng.random() < 0.5
                center[row] = rotate.clamp_center(q, angle[row], rng, args.jitter)
                img, by_rule = rotate.from_frame_rules(frame, clear_grid, valid_grid, angle[row], center[row], flip[row])
                for name, (y, v) in by_rule.items():
                    labels[name][0][row], labels[name][1][row] = y, v
                rows.append(row); crops.append(img)
        x[rows] = to_uint8(np.stack(crops))
        if (f + 1) % 100 == 0 or f + 1 == nf:
            print(f"  {f + 1}/{nf} frames, {time.time() - t0:.0f}s")
    x.flush()

    stats = {}
    for name, (y, v) in labels.items():
        (EXT_DIR / name).mkdir(exist_ok=True)
        np.save(EXT_DIR / name / "y.npy", y)
        np.save(EXT_DIR / name / "valid.npy", v)
        stats[name] = {"min_agreement": rotate.RULES[name], "dropped_share": float(1 - v.mean()),
                       "landable_share_of_kept": float(y[v > 0].mean())}
    write_meta(EXT_DIR / "meta.json", {
        "what": "extension: Type B arbitrary-angle crops; same images for every rule, labels per rule",
        "source": str(src), "versions": args.versions, "original_crops": n, "crops": total,
        "row_order": "c*original_crops + i = version c of crop i",
        "seed": args.seed, "jitter_px": args.jitter, "original_landable_share": float((clear >= 500).mean()),
        "rules": stats,
        "angle_deg": angle.round(3).tolist(), "flip": flip.tolist(), "center_px": center.round(3).tolist(),
    })
    for name, s in stats.items():
        print(f"  {name}: dropped {s['dropped_share']:.1%}, landable share of kept {s['landable_share_of_kept']:.3f}")


if __name__ == "__main__":
    main()
