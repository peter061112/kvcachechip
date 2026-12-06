#!/usr/bin/env python3
"""Run KVC-1000 golden accuracy, cycle/transaction simulator, and PPA/TCO benchmarks.

Outputs deterministic JSON evidence report to ``reports/sim_ppa_tco_report.json``.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np

# Allow execution as either module or standalone script
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim.golden import (
    Q_FP8_E4M3,
    Q_INT4_GRP,
    Q_INT8,
    cosine_similarity,
    quant_tensor_roundtrip,
)
from sim.ppa_tco import compute_chip_ppa_bom, compute_tco_comparison
from sim.simulator import default_benchmark_suite, simulate_scenario


def evaluate_quantization_accuracy() -> dict:
    """Evaluate golden QCE accuracy on realistic heavy-tail LLM KV distributions."""
    rng = np.random.default_rng(20261207)
    # Realistic LLM Key tensor: normal N(0, 0.8) + 6% heavy-tail outlier channels (+/- 6..18)
    n_elems = 16384
    base_kv = rng.normal(loc=0.0, scale=0.85, size=n_elems)
    outlier_mask = rng.random(n_elems) < 0.06
    outlier_signs = rng.choice([-1.0, 1.0], size=n_elems)
    outlier_vals = outlier_signs * rng.uniform(6.0, 18.0, size=n_elems)
    kv_heavy_tail = np.where(outlier_mask, outlier_vals, base_kv)

    # Also evaluate smoother Value / MLA latent tensor N(0, 1.0)
    kv_normal = rng.normal(loc=0.0, scale=1.0, size=n_elems)

    results = {}
    for mode_name, mode_id, gate in [
        ("FP8_E4M3", Q_FP8_E4M3, 0.998),
        ("INT8", Q_INT8, 0.998),
        ("INT4_OUTLIER", Q_INT4_GRP, 0.990),
    ]:
        rec_heavy = quant_tensor_roundtrip(kv_heavy_tail, mode_id)
        rec_norm = quant_tensor_roundtrip(kv_normal, mode_id)
        cos_heavy = cosine_similarity(kv_heavy_tail, rec_heavy)
        cos_norm = cosine_similarity(kv_normal, rec_norm)
        results[mode_name] = {
            "cosine_sim_heavy_tail_key": round(cos_heavy, 6),
            "cosine_sim_normal_value_mla": round(cos_norm, 6),
            "min_cosine_sim": round(min(cos_heavy, cos_norm), 6),
            "gate_threshold": gate,
            "passed": bool(min(cos_heavy, cos_norm) >= gate),
        }
    return results


def main() -> int:
    ppa = compute_chip_ppa_bom()
    quant_acc = evaluate_quantization_accuracy()

    sim_entries = []
    tco_entries = []
    for sc in default_benchmark_suite():
        res = simulate_scenario(sc)
        tco = compute_tco_comparison(res, ppa)
        entry = res.to_dict()
        entry["description"] = sc.description
        entry["expect_favorable"] = sc.expect_favorable
        entry["tco"] = tco
        sim_entries.append(entry)
        tco_entries.append(tco)

    # Evaluate KPI Acceptance Gates on anchored 128K-1M DeepSeek-V3 (MLA) & Qwen3 (GQA) scenarios
    anchor_ids = {
        "ds_v3_mla_128k_agent",
        "ds_v3_mla_512k_agent",
        "ds_v3_mla_1m_repo",
        "qwen3_72b_gqa_128k_agent",
        "qwen3_235b_moe_256k_agent",
    }
    anchors = [e for e in sim_entries if e["scenario_id"] in anchor_ids]
    boundaries = [e for e in sim_entries if not e["expect_favorable"]]

    min_cap_gain = min(e["capacity_gain_x"] for e in anchors)
    min_ttft_red = min(e["ttft_reduction_pct"] for e in anchors)
    min_tco_red = min(e["tco"]["tco_reduction_pct"] for e in anchors)

    gates = {
        "capacity_gain_ge_8x": {
            "measured": min_cap_gain,
            "threshold": 8.0,
            "passed": bool(min_cap_gain >= 8.0),
        },
        "ttft_reduction_ge_50pct": {
            "measured": min_ttft_red,
            "threshold": 50.0,
            "passed": bool(min_ttft_red >= 50.0),
        },
        "tco_reduction_ge_30pct": {
            "measured": min_tco_red,
            "threshold": 30.0,
            "passed": bool(min_tco_red >= 30.0),
        },
        "quant_fp8_cossim_ge_0998": {
            "measured": quant_acc["FP8_E4M3"]["min_cosine_sim"],
            "threshold": 0.998,
            "passed": quant_acc["FP8_E4M3"]["passed"],
        },
        "quant_int8_cossim_ge_0998": {
            "measured": quant_acc["INT8"]["min_cosine_sim"],
            "threshold": 0.998,
            "passed": quant_acc["INT8"]["passed"],
        },
        "quant_int4_cossim_ge_0990": {
            "measured": quant_acc["INT4_OUTLIER"]["min_cosine_sim"],
            "threshold": 0.990,
            "passed": quant_acc["INT4_OUTLIER"]["passed"],
        },
        "tdp_within_150_250w": {
            "measured": ppa["card_total_tdp_w"],
            "threshold": "150-250W",
            "passed": bool(150.0 <= ppa["card_total_tdp_w"] <= 250.0),
        },
        "unfavorable_boundaries_disclosed": {
            "measured": len(boundaries),
            "threshold": ">=2 explicit non-advantage regimes verified",
            "passed": bool(len(boundaries) >= 2 and all(not b["favorable"] for b in boundaries)),
        },
    }

    report = {
        "chip": "KVC-1000",
        "ppa_bom": ppa,
        "quantization_accuracy": quant_acc,
        "benchmarks": sim_entries,
        "acceptance_gates": gates,
        "all_gates_passed": all(g["passed"] for g in gates.values()),
    }

    out_path = ROOT / "reports" / "sim_ppa_tco_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("=== KVC-1000 PPA & Benchmark Summary ===")
    print(
        f"Silicon: Main Die {ppa['main_die_area_mm2']} mm2 (N4) + IO Chiplet "
        f"{ppa['io_chiplet_area_mm2']} mm2 (N6) = {ppa['total_silicon_area_mm2']} mm2 | "
        f"Card {ppa['card_total_power_typ_w']}W typ / {ppa['card_total_tdp_w']}W TDP"
    )
    for k, v in quant_acc.items():
        print(
            f"Quant {k:12s}: heavy-key={v['cosine_sim_heavy_tail_key']:.6f}, "
            f"normal={v['cosine_sim_normal_value_mla']:.6f} -> {'PASS' if v['passed'] else 'FAIL'}"
        )
    print("\nScenario Benchmarks:")
    for e in sim_entries:
        print(
            f"  {e['scenario_id']:38s} | Cap {e['capacity_gain_x']:5.1f}x | "
            f"TTFT {e['baseline_ttft_ms']:7.1f}->{e['kvc_ttft_ms']:6.1f}ms ({e['ttft_reduction_pct']:+6.1f}%) | "
            f"TCO {e['tco']['tco_reduction_pct']:+5.1f}% | {e['bottleneck']}"
        )
    print(f"\nReport written to: {out_path}")
    print(f"ALL SIM/PPA/TCO GATES PASSED: {report['all_gates_passed']}")
    return 0 if report["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
