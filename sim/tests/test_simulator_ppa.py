"""Acceptance tests for KVC-1000 simulator, PPA/BOM, and TCO KPI gates."""

from __future__ import annotations

import json
from pathlib import Path

from sim.ppa_tco import compute_chip_ppa_bom, compute_tco_comparison
from sim.run_benchmarks import evaluate_quantization_accuracy, main as run_benchmarks_main
from sim.simulator import default_benchmark_suite, simulate_scenario


def test_chip_ppa_within_budget() -> None:
    ppa = compute_chip_ppa_bom()
    assert ppa["main_die_area_mm2"] == 218.0
    assert ppa["io_chiplet_area_mm2"] == 88.0
    assert ppa["total_silicon_area_mm2"] == 306.0
    assert 150.0 <= ppa["card_total_tdp_w"] <= 250.0
    assert ppa["main_die_yield_pct"] > 75.0
    assert ppa["io_chiplet_yield_pct"] > 88.0


def test_anchor_workloads_meet_kpi_gates_and_boundaries_disclosed() -> None:
    ppa = compute_chip_ppa_bom()
    suite = {sc.scenario_id: sc for sc in default_benchmark_suite()}

    anchor_ids = [
        "ds_v3_mla_128k_agent",
        "ds_v3_mla_512k_agent",
        "ds_v3_mla_1m_repo",
        "qwen3_72b_gqa_128k_agent",
        "qwen3_235b_moe_256k_agent",
    ]
    for sid in anchor_ids:
        res = simulate_scenario(suite[sid])
        tco = compute_tco_comparison(res, ppa)
        assert res.capacity_gain_x >= 8.0, f"{sid} cap gain {res.capacity_gain_x} < 8x"
        assert res.ttft_reduction_pct >= 50.0, f"{sid} TTFT red {res.ttft_reduction_pct}% < 50%"
        assert tco["tco_reduction_pct"] >= 30.0, f"{sid} TCO red {tco['tco_reduction_pct']}% < 30%"
        assert res.favorable is True

    # L2 NDP Sparse Attention keeps cold-DDR decode TPOT reasonable (<40 ms vs hundreds for dense!)
    sparse_res = simulate_scenario(suite["qwen3_72b_sparse_nsa_256k_cold_decode"])
    dense_cold = simulate_scenario(suite["boundary_dense_gqa_512k_cold_decode"])
    assert sparse_res.tx_ndp_scan_us > 0.0
    assert sparse_res.kvc_tpot_ms < dense_cold.kvc_tpot_ms / 5.0

    # Explicit unfavorable boundaries must honestly report favorable=False
    short_res = simulate_scenario(suite["boundary_short_8k_no_reuse"])
    short_tco = compute_tco_comparison(short_res, ppa)
    assert short_res.favorable is False
    assert short_tco["tco_reduction_pct"] < 0.0  # honestly worse on 0-reuse short context!
    assert dense_cold.favorable is False


def test_benchmark_cli_and_report_generation() -> None:
    rc = run_benchmarks_main()
    assert rc == 0
    report_path = Path(__file__).resolve().parent.parent.parent / "reports" / "sim_ppa_tco_report.json"
    data = json.loads(report_path.read_text(encoding="utf-8"))
    assert data["all_gates_passed"] is True
    for k, v in data["acceptance_gates"].items():
        assert v["passed"] is True, f"Gate failed: {k}: {v}"
    quant = evaluate_quantization_accuracy()
    assert quant["FP8_E4M3"]["passed"]
    assert quant["INT8"]["passed"]
    assert quant["INT4_OUTLIER"]["passed"]
