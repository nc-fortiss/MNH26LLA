"""Print the markdown tables of docs/3_results.md, with the v1 baseline.

Robustness scores come from the team's unified evaluation (pipeline/evaluate.py, since
2026-10-08): pipeline/runs/robustness_eval.json, plus runs/eval_unified.json for v2 runs
scored separately. Stage scores and the hardware fit come from runs/*/results.json.

    python analysis/results_table.py            (from akida_v2/, any Python with the standard library)
"""
import json
from pathlib import Path

V2 = Path(__file__).resolve().parent.parent
V1_BASELINE = V2.parent / "pipeline" / "runs" / "big_relight_gen"
ORDER = ["v2_port", "v2_8bit", "v2_gelu", "v2_silu", "v2_res", "v2_res_skip", "v2_plain6", "v2_res_gelu",
         "v2_res_gelu_s1", "v2_invres", "v2_context", "v2_stem7"]
STRESS = ("val", "val_rot", "val_rot_crop", "shade_mean", "shade_worst", "relit_mean", "relit_worst")
UNIFIED = [V2.parent / "pipeline" / "runs" / "robustness_eval.json", V2 / "runs" / "eval_unified.json"]


def load(d: Path):
    f = d / "results.json"
    if not f.exists():
        return None
    r = json.loads(f.read_text())
    r["config"] = json.loads((d / "config.json").read_text())
    return r


def main():
    runs = {"v1 big_relight_gen": load(V1_BASELINE)}
    names = ORDER + sorted(p.name for p in (V2 / "runs").iterdir()
                           if p.is_dir() and p.name not in ORDER and not p.name.endswith("_quick"))
    runs.update({n: r for n in names if (r := load(V2 / "runs" / n))})
    unified = {}
    for f in UNIFIED:
        if f.exists():
            unified.update(json.loads(f.read_text()))

    print("| run | bits | act | params | " + " | ".join(STRESS) + " |")
    print("|---|---|---|---|" + "---|" * len(STRESS))
    for n, r in runs.items():
        c, s = r["config"], unified.get(n.removeprefix("v1 "), {})
        bits = c.get("weight_bits", 4)
        print(f"| `{n}` | {bits} | {c.get('activation', 'relu6')} | {r['params'] / 1000:.0f}k | "
              + " | ".join(f"{s[k]['auc']:.4f}" if k in s else "-" for k in STRESS) + " |")

    print("\n| run | float | ptq | qat | akida | float - akida | rec@1%FPR (akida) | sim = qat | minutes |")
    print("|---|---|---|---|---|---|---|---|---|")
    for n, r in runs.items():
        a = r["akida"]
        print(f"| `{n}` | " + " | ".join(f"{r[k]['auc']:.4f}" for k in ("float", "ptq", "qat", "akida"))
              + f" | {r['float']['auc'] - a['auc']:+.4f} | {a['rec_at_1fpr']:.3f} | "
              + f"{'exact' if a.get('max_abs_diff_vs_qat', 1) == 0 else round(a['max_abs_diff_vs_qat'], 3)} | {r['minutes']} |")

    print("\n| run | FourNodesIPv2 (16 NPs) | TwelveNodesIPv2 (48 NPs) |")
    print("|---|---|---|")
    for n, r in runs.items():
        hw = r.get("hardware", {})
        if "FourNodesIPv2" not in hw:
            continue
        cell = lambda h: (f"{h['nps_busiest_pass']} NPs, {h['passes']} pass{'es' if h['passes'] > 1 else ''}"
                          if h["fits"] else "does not map")
        print(f"| `{n}` | {cell(hw['FourNodesIPv2'])} | {cell(hw['TwelveNodesIPv2'])} |")


if __name__ == "__main__":
    main()
