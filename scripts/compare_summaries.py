"""Compare two train_multiscale.py summaries, e.g. the published model against the hq-relabel retrain.

Usage:
    python scripts/compare_summaries.py results/argus_global_summary_base.json results/argus_global_summary_hq.json
"""

import argparse
import json
from typing import Any, Dict, List, Tuple

SPLITS: Tuple[Tuple[str, str], ...] = (("test_unseen_by_scale", "Uniform"), ("test_ood_clustered_by_scale", "OOD"))


def _metrics(scale: Dict[str, Any]) -> Dict[str, float]:
    clus = scale["clustering_argus_per_scale_eps"]
    route = scale["routing"]
    warm = scale["argus_warmstart_alns_curves"]
    return {
        "tr_auroc": float(clus["anchor_kl_truck_auroc"]),
        "dr_auroc": float(clus["anchor_kl_drone_auroc"]),
        "bb2_min": float(route["argus_kl2opt_mean_min"]),
        "bb2_gap": float(route["argus_kl2opt_gap_pct"]),
        "p200_min": float(warm["200"]["makespan_mean_min"]),
        "p200_gap": float(warm["200"]["gap_vs_alns_pct"]),
    }


def compare(base: Dict[str, Any], new: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    for key, label in SPLITS:
        for n in sorted(base.get(key, {}), key=int):
            if n not in new.get(key, {}):
                continue
            b, h = _metrics(base[key][n]), _metrics(new[key][n])
            rows.append({"set": f"{label} N={n}", "base": b, "new": h})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("new")
    args = ap.parse_args()
    with open(args.base, encoding="utf-8") as f:
        base = json.load(f)
    with open(args.new, encoding="utf-8") as f:
        new = json.load(f)

    rows = compare(base, new)
    hdr = f"{'Test set':<14} {'TrAU base->new':>17} {'DrAU base->new':>17} {'BB2@0 gap % base->new':>24} {'Plain@200 gap % base->new':>27}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        b, h = r["base"], r["new"]
        print(
            f"{r['set']:<14} {b['tr_auroc']:>7.4f} -> {h['tr_auroc']:<7.4f} {b['dr_auroc']:>7.4f} -> {h['dr_auroc']:<7.4f}"
            f" {b['bb2_gap']:>10.2f} -> {h['bb2_gap']:<10.2f} {b['p200_gap']:>12.2f} -> {h['p200_gap']:<10.2f}"
        )
    d_bb2 = [r["new"]["bb2_gap"] - r["base"]["bb2_gap"] for r in rows]
    d_p200 = [r["new"]["p200_gap"] - r["base"]["p200_gap"] for r in rows]
    if rows:
        print(f"\nBB2@0 gap change (new - base): {min(d_bb2):+.2f} to {max(d_bb2):+.2f} points")
        print(f"Plain@200 gap change (new - base): {min(d_p200):+.2f} to {max(d_p200):+.2f} points")
        print("Negative = the new model is closer to Ref-ALNS@500.")


if __name__ == "__main__":
    main()
