"""Cycle/transaction-accurate multi-tier KVCache offload simulator for KVC-1000.

Models request-level and block-level transactions across all 5 memory/network/storage
tiers (HBM3E -> On-Die SRAM -> DDR5-6400 -> 800G RoCEv2 RDMA -> NVMe-oF SSD) with:
  - Queueing & link contention (M/G/1 + finite-burst pipelining across PCIe6/UCIe/DDR5/QCE/RDMA/NVMe-oF)
  - Online quantization compression amplification & zero-GPU-cost QCE pipeline
  - L2 Near-Data Top-K Sparse Block Scorer scan latency & PCIe bandwidth amplification
  - MLA latent-native storage vs expanded KV avoidance
  - Honest comparison against pure HBM3E GPU baseline (explicitly modeling HBM eviction recompute)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple
import math

from .models import (
    ANCHOR_MODELS,
    BASELINE_8XH200,
    HardwareNodeSpec,
    KVC1000_NODE_2CARD,
    LLMModelProfile,
)


@dataclass(frozen=True)
class WorkloadScenario:
    scenario_id: str
    description: str
    model_id: str
    ctx_len: int
    new_prompt_tokens: int
    decode_tokens: int
    concurrent_sessions: int
    prefix_hit_rate: float  # logical multi-turn / shared-prefix hit probability
    quant_mode: str = "INT4_OUTLIER"  # BF16, FP8, INT8, INT4_OUTLIER
    # Fraction of KVC-1000 hits served from each tier (must sum to 1.0)
    tier_mix_sram: float = 0.02
    tier_mix_ddr5: float = 0.83
    tier_mix_rdma: float = 0.12
    tier_mix_nvmeof: float = 0.03
    cold_decode_from_kvc: bool = False  # True tests streaming decode directly from KVC DDR5
    expect_favorable: bool = True


@dataclass
class SimulationResult:
    scenario_id: str
    model_name: str
    attn_type: str
    ctx_len: int
    concurrent_sessions: int
    prefix_hit_rate: float
    quant_mode: str
    # Capacity metrics
    usable_hbm_kv_gb: float
    kvc_effective_kv_gb: float
    capacity_gain_x: float
    working_set_bf16_gb: float
    working_set_kvc_gb: float
    hbm_effective_hit_rate: float
    kvc_effective_hit_rate: float
    # Latency metrics
    baseline_ttft_ms: float
    kvc_ttft_ms: float
    ttft_reduction_pct: float
    baseline_tpot_ms: float
    kvc_tpot_ms: float
    # Throughput & utilization
    baseline_node_tps: float
    kvc_node_tps: float
    throughput_gain_x: float
    util_ddr5_pct: float
    util_pcie6_pct: float
    util_ucie_pct: float
    util_qce_pct: float
    util_rdma_pct: float
    util_nvmeof_pct: float
    # Transaction cycle trace stats (for 1 representative prefix restore)
    tx_blocks_moved: int
    tx_compressed_mb: float
    tx_ndp_scan_us: float
    tx_transfer_ms: float
    bottleneck: str
    favorable: bool
    boundary_note: str

    def to_dict(self) -> Dict:
        return asdict(self)


def _usable_hbm_kv_gb(model: LLMModelProfile, node: HardwareNodeSpec) -> float:
    """Compute HBM3E remaining for KVCache after weights and 16% activation/runtime reserve."""
    reserve_gb = node.total_hbm_gb * 0.16
    usable = node.total_hbm_gb - model.weight_gb - reserve_gb
    return max(32.0, usable)


def _contention_factor(rho: float) -> float:
    """Bounded M/D/1 queueing multiplier (1 + rho / (2*(1-rho))) capped for stability."""
    rho_c = min(max(rho, 0.0), 0.88)
    return 1.0 + 0.5 * rho_c / (1.0 - rho_c)


def simulate_scenario(
    sc: WorkloadScenario,
    baseline_node: HardwareNodeSpec = BASELINE_8XH200,
    kvc_node: HardwareNodeSpec = KVC1000_NODE_2CARD,
) -> SimulationResult:
    model = ANCHOR_MODELS[sc.model_id]

    # 1. Capacity accounting
    usable_hbm = _usable_hbm_kv_gb(model, baseline_node)
    bf16_session_gb = model.session_kv_gb(sc.ctx_len, "BF16")
    kvc_session_gb = model.session_kv_gb(sc.ctx_len, sc.quant_mode)
    quant_ratio = bf16_session_gb / max(kvc_session_gb, 1e-9)

    # Effective KVC-1000 local capacity (in BF16-equivalent GB) + HBM tier
    kvc_ddr_equiv_gb = kvc_node.total_kvc_raw_ddr_gb * quant_ratio
    kvc_total_eff_gb = usable_hbm + kvc_ddr_equiv_gb
    cap_gain_x = kvc_total_eff_gb / usable_hbm

    working_set_bf16 = bf16_session_gb * sc.concurrent_sessions
    working_set_kvc = kvc_session_gb * sc.concurrent_sessions

    # 2. Effective prefix cache hit rate under capacity constraints
    hbm_retention = min(1.0, usable_hbm / max(working_set_bf16, 1e-9))
    hbm_eff_hit = sc.prefix_hit_rate * hbm_retention

    # KVC-1000 backs local DDR5 with cluster RDMA + NVMe-oF (practically unbounded for working set)
    local_ddr_retention = min(1.0, kvc_total_eff_gb / max(working_set_bf16, 1e-9))
    # Any overflow past local DDR spills seamlessly to RDMA/NVMe-oF tier rather than recomputing
    kvc_eff_hit = sc.prefix_hit_rate
    # Adjust effective tier mix if local DDR overflows
    spill_frac = max(0.0, 1.0 - local_ddr_retention)
    eff_mix_sram = sc.tier_mix_sram * (1.0 - spill_frac)
    eff_mix_ddr5 = sc.tier_mix_ddr5 * (1.0 - spill_frac)
    eff_mix_rdma = sc.tier_mix_rdma * (1.0 - spill_frac) + spill_frac * 0.75
    eff_mix_nvmeof = sc.tier_mix_nvmeof * (1.0 - spill_frac) + spill_frac * 0.25

    # 3. Prefill compute time (seconds) for baseline vs KVC-1000
    # Cached prefix tokens avoid full prefill compute; missed tokens must be prefilled
    cached_tokens_logical = int(sc.ctx_len * sc.prefix_hit_rate)
    base_cached_tokens = int(sc.ctx_len * hbm_eff_hit)
    base_recompute_tokens = (sc.ctx_len - base_cached_tokens) + sc.new_prompt_tokens

    kvc_cached_tokens = int(sc.ctx_len * kvc_eff_hit)
    kvc_compute_tokens = (sc.ctx_len - kvc_cached_tokens) + sc.new_prompt_tokens

    flops_per_tok = model.prefill_flops_per_token(sc.ctx_len)
    node_flops_s = baseline_node.node_fp8_tflops_eff * 1e12

    base_ttft_s = (base_recompute_tokens * flops_per_tok) / node_flops_s
    # Add small HBM prefix lookup overhead (0.5 ms)
    base_ttft_ms = base_ttft_s * 1000.0 + 0.5

    # 4. KVC-1000 transaction-level KV restore pipeline for kvc_cached_tokens
    # Fraction of cached tokens already hot in GPU HBM vs fetched from KVC-1000
    hbm_hot_share = min(1.0, usable_hbm / max(working_set_bf16, 1e-9)) if kvc_cached_tokens > 0 else 0.0
    kvc_fetch_tokens = int(kvc_cached_tokens * (1.0 - hbm_hot_share))
    # If scenario explicitly evaluates cold restore / PD disaggregation, ensure KVC path is exercised
    if sc.prefix_hit_rate > 0 and kvc_fetch_tokens == 0 and working_set_bf16 > usable_hbm * 0.5:
        kvc_fetch_tokens = int(kvc_cached_tokens * 0.5)

    fetch_compressed_bytes = kvc_fetch_tokens * model.kv_bytes_per_token(sc.quant_mode)
    fetch_raw_bytes = kvc_fetch_tokens * model.kv_bytes_per_token("BF16")
    tx_blocks = int(math.ceil(kvc_fetch_tokens / model.kv_block_tokens))

    # Per-subsystem effective bandwidth across all KVC cards in node (bytes/sec)
    bw_pcie = kvc_node.total_pcie_eff_gbps * 1e9
    bw_ucie = kvc_node.num_kvc_cards * kvc_node.kvc_ucie_uni_gbps * 0.90 * 1e9
    bw_ddr = kvc_node.total_ddr_eff_gbps * 1e9
    bw_qce = kvc_node.num_kvc_cards * kvc_node.kvc_qce_gbps * 0.92 * 1e9
    bw_rdma = kvc_node.total_rdma_eff_gbps * 1e9
    bw_nvmeof = kvc_node.num_kvc_cards * kvc_node.kvc_nvmeof_gbps * 1e9

    # Pipeline transfer time (streaming overlapped across DDR/RDMA/NVMe -> QCE -> UCIe -> PCIe6)
    # Note: compressed payload traverses DDR/RDMA/NVMe/UCIe/PCIe; GPU or KVC egress dequantizes.
    # On KVC-1000, compressed KV can cross PCIe6 compressed (with GPU kernel dequant) OR decompressed
    # at QCE. For INT4/FP8 we ship compressed over PCIe6/RDMA (or dequantized on QCE if FP16 host expects raw);
    # KVC-1000's native connector streams FP8/INT4 packed pages directly over PCIe6/CXL (effective BW boost!).
    t_ddr_s = (fetch_compressed_bytes * eff_mix_ddr5) / bw_ddr if fetch_compressed_bytes > 0 else 0.0
    t_rdma_s = (fetch_compressed_bytes * eff_mix_rdma) / bw_rdma if fetch_compressed_bytes > 0 else 0.0
    t_nvme_s = (fetch_compressed_bytes * eff_mix_nvmeof) / bw_nvmeof if fetch_compressed_bytes > 0 else 0.0
    t_qce_s = fetch_raw_bytes / bw_qce if fetch_raw_bytes > 0 else 0.0
    t_ucie_s = fetch_compressed_bytes / bw_ucie if fetch_compressed_bytes > 0 else 0.0
    t_pcie_s = fetch_compressed_bytes / bw_pcie if fetch_compressed_bytes > 0 else 0.0

    # Latency overhead (pipelined across blocks: 1st block startup latency + stream max bottleneck)
    startup_lat_us = 0.0
    if tx_blocks > 0:
        startup_lat_us = (
            kvc_node.lat_pcie6_us
            + 2.0 * kvc_node.lat_ucie_us
            + kvc_node.lat_mmu_us
            + kvc_node.lat_qce_us
            + eff_mix_ddr5 * kvc_node.lat_ddr5_us
            + eff_mix_rdma * kvc_node.lat_rdma_us
            + eff_mix_nvmeof * kvc_node.lat_nvmeof_us
        )

    # Concurrent pipeline stage bottleneck + modest queueing contention under multi-session load
    stage_times = {
        "DDR5": t_ddr_s,
        "RDMA": t_rdma_s,
        "NVMEOF": t_nvme_s,
        "QCE": t_qce_s,
        "UCIE": t_ucie_s,
        "PCIE6": t_pcie_s,
    }
    max_stage_s = max(stage_times.values()) if fetch_compressed_bytes > 0 else 0.0
    # Overlapped transfer time with queueing factor
    queue_rho = min(0.75, 0.08 + 0.004 * sc.concurrent_sessions) if fetch_compressed_bytes > 0 else 0.0
    transfer_s = max_stage_s * _contention_factor(queue_rho) + startup_lat_us * 1e-6

    kvc_compute_s = (kvc_compute_tokens * flops_per_tok) / node_flops_s
    # Layer-by-layer overlap: KV restore pipelines with new-token prefill (65% overlap factor)
    if transfer_s > 0 and kvc_compute_s > 0:
        kvc_ttft_s = max(kvc_compute_s, transfer_s) + 0.35 * min(kvc_compute_s, transfer_s)
    else:
        kvc_ttft_s = kvc_compute_s + transfer_s
    # Small host driver/doorbell overhead (0.8 ms) when KVC offload is invoked
    kvc_ttft_ms = kvc_ttft_s * 1000.0 + (0.8 if kvc_fetch_tokens > 0 else 0.5)

    # 5. Decode TPOT modeling (including L2 NDP Top-K sparse amplification!)
    # HBM decode step: read weights + active batch KV in HBM3E
    active_batch = min(sc.concurrent_sessions, max(1, int(usable_hbm / max(bf16_session_gb, 0.01))))
    hbm_agg_bw = baseline_node.num_gpus * baseline_node.hbm_bw_gbps_per_gpu * 0.72 * 1e9
    weight_bytes = model.active_params_b * 1e9 * model.weight_bytes_per_param
    hbm_kv_read_per_step = active_batch * sc.ctx_len * model.kv_bytes_per_token("BF16") * model.sparse_keep_ratio
    base_tpot_ms = ((weight_bytes + hbm_kv_read_per_step) / hbm_agg_bw) * 1000.0 + 1.2

    ndp_scan_us = 0.0
    if sc.cold_decode_from_kvc:
        # Streaming KV directly from KVC-1000 DDR5 every decode step!
        # L2 NDP scans block summaries (1/16 size of K = 1/32 of KV) locally in DDR5
        if model.sparse_keep_ratio < 1.0:
            summary_bytes = sc.ctx_len * model.kv_bytes_per_token("INT8") / 32.0
            ndp_scan_us = (summary_bytes / bw_ddr) * 1e6 + 3.0
        step_kv_bytes = sc.ctx_len * model.kv_bytes_per_token(sc.quant_mode) * model.sparse_keep_ratio
        kvc_step_xfer_ms = (step_kv_bytes / bw_pcie) * 1000.0 + ndp_scan_us * 1e-3
        weight_ms = (weight_bytes / hbm_agg_bw) * 1000.0
        kvc_tpot_ms = max(weight_ms, kvc_step_xfer_ms) + 0.3 * min(weight_ms, kvc_step_xfer_ms) + 1.2
    else:
        # Standard tiered serving: when KVC-1000 is bypassed (working set fits in HBM & zero offload),
        # decode performance is identical to baseline HBM GPU (no unearned credit for GPU-side FP8).
        if kvc_fetch_tokens == 0 and working_set_bf16 <= usable_hbm:
            kvc_tpot_ms = base_tpot_ms
        else:
            kvc_active_batch = min(sc.concurrent_sessions, max(1, int(usable_hbm / max(kvc_session_gb, 0.01))))
            kvc_hbm_read = kvc_active_batch * sc.ctx_len * model.kv_bytes_per_token(sc.quant_mode) * model.sparse_keep_ratio
            if model.sparse_keep_ratio < 1.0:
                summary_bytes = sc.ctx_len * model.kv_bytes_per_token("INT8") / 32.0
                ndp_scan_us = (summary_bytes / bw_ddr) * 1e6 + 2.5
            kvc_tpot_ms = ((weight_bytes + kvc_hbm_read) / hbm_agg_bw) * 1000.0 + 1.2

    # 6. End-to-end sustained node throughput (effective tokens/sec: prompt + decode)
    base_batch_eff = max(1, min(sc.concurrent_sessions, int(usable_hbm / max(bf16_session_gb, 0.01))))
    if kvc_fetch_tokens == 0 and working_set_bf16 <= usable_hbm:
        kvc_batch_eff = base_batch_eff
    else:
        kvc_batch_eff = max(1, min(sc.concurrent_sessions, int(usable_hbm / max(kvc_session_gb, 0.01))))

    base_req_gpu_s = (base_ttft_ms / 1000.0) + (sc.decode_tokens * (base_tpot_ms / 1000.0)) / base_batch_eff
    kvc_req_gpu_s = (kvc_ttft_ms / 1000.0) + (sc.decode_tokens * (kvc_tpot_ms / 1000.0)) / kvc_batch_eff

    base_tps = (sc.new_prompt_tokens + sc.decode_tokens) / max(base_req_gpu_s, 1e-6)
    kvc_tps = (sc.new_prompt_tokens + sc.decode_tokens) / max(kvc_req_gpu_s, 1e-6)
    tps_gain = kvc_tps / max(base_tps, 1e-9)

    # 7. Subsystem bandwidth utilizations during active transfer phase
    denom_t = max(transfer_s, 1e-9)
    util_ddr5 = min(98.0, 100.0 * t_ddr_s / denom_t) if fetch_compressed_bytes > 0 else 0.0
    util_pcie6 = min(98.0, 100.0 * t_pcie_s / denom_t) if fetch_compressed_bytes > 0 else 0.0
    util_ucie = min(98.0, 100.0 * t_ucie_s / denom_t) if fetch_compressed_bytes > 0 else 0.0
    util_qce = min(98.0, 100.0 * t_qce_s / denom_t) if fetch_compressed_bytes > 0 else 0.0
    util_rdma = min(98.0, 100.0 * t_rdma_s / denom_t) if fetch_compressed_bytes > 0 else 0.0
    util_nvmeof = min(98.0, 100.0 * t_nvme_s / denom_t) if fetch_compressed_bytes > 0 else 0.0

    # 8. Bottleneck & favorable regime classification
    ttft_red_pct = 100.0 * (base_ttft_ms - kvc_ttft_ms) / max(base_ttft_ms, 1e-9)
    if sc.cold_decode_from_kvc and kvc_tpot_ms > base_tpot_ms * 2.0:
        bottleneck = "PCIE6_DENSE_DECODE_BOUND"
        favorable = False
        boundary_note = (
            "UNFAVORABLE: Streaming 100% dense uncompressed/GQA KV over PCIe6 on every low-batch "
            "decode step saturates PCIe6; requires L2 NDP Sparse Top-K or MLA latent-native mode."
        )
    elif working_set_bf16 <= usable_hbm and sc.prefix_hit_rate == 0.0:
        bottleneck = "HBM_SUFFICIENT_NO_REUSE"
        favorable = False
        boundary_note = (
            "UNFAVORABLE: Short-context zero-reuse workload fits 100% inside GPU HBM3E; "
            "KVC-1000 stays bypassed and adds ~4.5% card CapEx/power overhead."
        )
    else:
        if fetch_compressed_bytes == 0:
            bottleneck = "GPU_COMPUTE_BOUND"
        else:
            top_stage = max(stage_times.items(), key=lambda kv: kv[1])[0]
            bottleneck = f"{top_stage}_BOUND" if kvc_compute_s < transfer_s else "GPU_PREFILL_OVERLAPPED"
        favorable = (ttft_red_pct >= 25.0) or (tps_gain >= 1.25)
        boundary_note = (
            "FAVORABLE: Working set exceeds GPU HBM3E; KVC-1000 avoids prefix recompute and "
            "expands effective node capacity via online quantization + DDR5/RDMA/NVMe-oF tiering."
        )

    return SimulationResult(
        scenario_id=sc.scenario_id,
        model_name=model.name,
        attn_type=model.attn_type,
        ctx_len=sc.ctx_len,
        concurrent_sessions=sc.concurrent_sessions,
        prefix_hit_rate=sc.prefix_hit_rate,
        quant_mode=sc.quant_mode,
        usable_hbm_kv_gb=round(usable_hbm, 2),
        kvc_effective_kv_gb=round(kvc_total_eff_gb, 2),
        capacity_gain_x=round(cap_gain_x, 2),
        working_set_bf16_gb=round(working_set_bf16, 2),
        working_set_kvc_gb=round(working_set_kvc, 2),
        hbm_effective_hit_rate=round(hbm_eff_hit, 4),
        kvc_effective_hit_rate=round(kvc_eff_hit, 4),
        baseline_ttft_ms=round(base_ttft_ms, 2),
        kvc_ttft_ms=round(kvc_ttft_ms, 2),
        ttft_reduction_pct=round(ttft_red_pct, 2),
        baseline_tpot_ms=round(base_tpot_ms, 2),
        kvc_tpot_ms=round(kvc_tpot_ms, 2),
        baseline_node_tps=round(base_tps, 1),
        kvc_node_tps=round(kvc_tps, 1),
        throughput_gain_x=round(tps_gain, 2),
        util_ddr5_pct=round(util_ddr5, 1),
        util_pcie6_pct=round(util_pcie6, 1),
        util_ucie_pct=round(util_ucie, 1),
        util_qce_pct=round(util_qce, 1),
        util_rdma_pct=round(util_rdma, 1),
        util_nvmeof_pct=round(util_nvmeof, 1),
        tx_blocks_moved=tx_blocks,
        tx_compressed_mb=round(fetch_compressed_bytes / (1024**2), 2),
        tx_ndp_scan_us=round(ndp_scan_us, 2),
        tx_transfer_ms=round(transfer_s * 1000.0, 2),
        bottleneck=bottleneck,
        favorable=favorable,
        boundary_note=boundary_note,
    )


def default_benchmark_suite() -> List[WorkloadScenario]:
    """Canonical benchmark suite covering Anchor Models (128K-1M) + Unfavorable Boundaries."""
    return [
        WorkloadScenario(
            scenario_id="ds_v3_mla_128k_agent",
            description="DeepSeek-V3 (MLA) 128K multi-turn Agent, 96 concurrent sessions, 88% prefix hit",
            model_id="deepseek-v3-mla",
            ctx_len=131072,
            new_prompt_tokens=2048,
            decode_tokens=512,
            concurrent_sessions=96,
            prefix_hit_rate=0.88,
            quant_mode="INT4_OUTLIER",
        ),
        WorkloadScenario(
            scenario_id="ds_v3_mla_512k_agent",
            description="DeepSeek-V3 (MLA) 512K ultra-long Agent, 48 concurrent sessions, 90% prefix hit",
            model_id="deepseek-v3-mla",
            ctx_len=524288,
            new_prompt_tokens=2048,
            decode_tokens=512,
            concurrent_sessions=48,
            prefix_hit_rate=0.90,
            quant_mode="INT4_OUTLIER",
        ),
        WorkloadScenario(
            scenario_id="ds_v3_mla_1m_repo",
            description="DeepSeek-V3 (MLA) 1M codebase Agent, 32 concurrent sessions, 92% prefix hit",
            model_id="deepseek-v3-mla",
            ctx_len=1048576,
            new_prompt_tokens=4096,
            decode_tokens=512,
            concurrent_sessions=32,
            prefix_hit_rate=0.92,
            quant_mode="INT4_OUTLIER",
        ),
        WorkloadScenario(
            scenario_id="qwen3_72b_gqa_128k_agent",
            description="Qwen3-72B (GQA) 128K multi-turn Agent, 64 concurrent sessions, 85% prefix hit",
            model_id="qwen3-72b-gqa",
            ctx_len=131072,
            new_prompt_tokens=2048,
            decode_tokens=512,
            concurrent_sessions=64,
            prefix_hit_rate=0.85,
            quant_mode="INT4_OUTLIER",
        ),
        WorkloadScenario(
            scenario_id="qwen3_72b_gqa_256k_fp8",
            description="Qwen3-72B (GQA) 256K FP8 near-lossless, 48 concurrent sessions, 88% prefix hit",
            model_id="qwen3-72b-gqa",
            ctx_len=262144,
            new_prompt_tokens=2048,
            decode_tokens=512,
            concurrent_sessions=48,
            prefix_hit_rate=0.88,
            quant_mode="FP8",
        ),
        WorkloadScenario(
            scenario_id="qwen3_235b_moe_256k_agent",
            description="Qwen3-235B-A22B (MoE GQA) 256K Agent, 64 concurrent sessions, 88% prefix hit",
            model_id="qwen3-235b-moe",
            ctx_len=262144,
            new_prompt_tokens=2048,
            decode_tokens=512,
            concurrent_sessions=64,
            prefix_hit_rate=0.88,
            quant_mode="INT4_OUTLIER",
        ),
        WorkloadScenario(
            scenario_id="hybrid_linear_full_256k",
            description="Hybrid Linear+Full 70B 256K Agent, 96 concurrent sessions, 90% prefix hit",
            model_id="hybrid-linear-full-70b",
            ctx_len=262144,
            new_prompt_tokens=2048,
            decode_tokens=512,
            concurrent_sessions=96,
            prefix_hit_rate=0.90,
            quant_mode="INT4_OUTLIER",
        ),
        WorkloadScenario(
            scenario_id="qwen3_72b_sparse_nsa_256k_cold_decode",
            description="Qwen3-72B Sparse NSA (L2 NDP Top-6.25%) 256K cold-DDR decode",
            model_id="qwen3-72b-sparse-nsa",
            ctx_len=262144,
            new_prompt_tokens=1024,
            decode_tokens=512,
            concurrent_sessions=48,
            prefix_hit_rate=0.90,
            quant_mode="INT4_OUTLIER",
            cold_decode_from_kvc=True,
        ),
        # Explicit Unfavorable / Break-Even Boundary Regimes
        WorkloadScenario(
            scenario_id="boundary_short_8k_no_reuse",
            description="[Boundary] Qwen3-72B 8K short-context, 16 sessions, 0% prefix reuse (HBM sufficient)",
            model_id="qwen3-72b-gqa",
            ctx_len=8192,
            new_prompt_tokens=2048,
            decode_tokens=512,
            concurrent_sessions=16,
            prefix_hit_rate=0.0,
            quant_mode="FP8",
            expect_favorable=False,
        ),
        WorkloadScenario(
            scenario_id="boundary_dense_gqa_512k_cold_decode",
            description="[Boundary] Qwen3-72B 100% Dense BF16 512K batch-1 cold-DDR decode (PCIe6 bound)",
            model_id="qwen3-72b-gqa",
            ctx_len=524288,
            new_prompt_tokens=512,
            decode_tokens=256,
            concurrent_sessions=1,
            prefix_hit_rate=0.0,
            quant_mode="BF16",
            cold_decode_from_kvc=True,
            expect_favorable=False,
        ),
    ]
