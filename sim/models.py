"""Anchored LLM model profiles and KVC-1000 / HBM-GPU hardware specs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class LLMModelProfile:
    name: str
    short_id: str
    attn_type: str  # "GQA", "MLA", "HYBRID", "SPARSE_GQA"
    num_layers: int
    full_attn_layers: int
    kv_heads: int
    head_dim: int
    # MLA-specific dimensions (0 for non-MLA)
    mla_dc: int = 0
    mla_dr: int = 0
    # Hybrid linear state bytes per session (fixed regardless of ctx)
    hybrid_fixed_state_bytes: int = 0
    # Sparse attention active keep ratio during decode (1.0 = dense)
    sparse_keep_ratio: float = 1.0
    # Active parameters (billions) for prefill/decode FLOP calculation
    active_params_b: float = 72.0
    total_params_b: float = 72.0
    weight_bytes_per_param: float = 1.0  # FP8 weights default in 2026 serving
    kv_block_tokens: int = 64

    @property
    def weight_gb(self) -> float:
        return (self.total_params_b * 1e9 * self.weight_bytes_per_param) / (1024**3)

    def kv_bytes_per_token(self, quant_mode: str = "BF16") -> float:
        """Return raw or compressed KVCache bytes/token across all layers."""
        if self.attn_type == "MLA":
            # Native latent storage: c_KV (mla_dc) + k_R (mla_dr)
            if quant_mode == "BF16":
                per_layer = (self.mla_dc + self.mla_dr) * 2.0
            elif quant_mode == "FP8":
                per_layer = (self.mla_dc + self.mla_dr) * 1.0
            elif quant_mode == "INT8":
                per_layer = (self.mla_dc + self.mla_dr) * 1.03  # +scale header
            elif quant_mode == "INT4_OUTLIER":
                # c_KV in INT4+Outlier (~0.5625 B/elem at G=32), k_R protected in FP8 (1.0 B/elem)
                per_layer = self.mla_dc * 0.5625 + self.mla_dr * 1.0
            else:
                raise ValueError(quant_mode)
            return self.full_attn_layers * per_layer

        # GQA / HYBRID full-attention layers / SPARSE_GQA
        elems_per_tok = self.full_attn_layers * self.kv_heads * self.head_dim * 2
        if quant_mode == "BF16":
            bpe = 2.0
        elif quant_mode == "FP8":
            bpe = 1.0
        elif quant_mode == "INT8":
            bpe = 1.03125  # 32B + 1B scale / 32
        elif quant_mode == "INT4_OUTLIER":
            # G=32: 16B INT4 + 2*(1.5B FP8+idx) + 1B scale = 20B / 32 = 0.625 B/elem
            # Plus typical ~10% Zero-RLE sparsity savings -> ~0.57 B/elem effective
            bpe = 0.57
        else:
            raise ValueError(quant_mode)
        return elems_per_tok * bpe

    def session_kv_gb(self, ctx_len: int, quant_mode: str = "BF16") -> float:
        kv_b = self.kv_bytes_per_token(quant_mode) * ctx_len + self.hybrid_fixed_state_bytes
        return kv_b / (1024**3)

    def prefill_flops_per_token(self, ctx_len: int) -> float:
        """Approximate FLOPs per prefilled token (linear projections + quadratic attention)."""
        linear_flops = 2.0 * self.active_params_b * 1e9
        # Attention QK^T + AV across context (avg attends to ctx_len/2)
        if self.attn_type == "MLA":
            # DeepSeek-V3 128 heads, qk_nope+rope=192, v=128
            attn_flops = self.full_attn_layers * 2.0 * 128 * (192 + 128) * (ctx_len * 0.5)
        else:
            # GQA: assume 8x query heads per KV head (e.g. 64 Q heads for 8 KV heads)
            q_heads = max(self.kv_heads * 8, 32)
            attn_flops = self.full_attn_layers * 4.0 * q_heads * self.head_dim * (ctx_len * 0.5)
        return linear_flops + attn_flops


@dataclass(frozen=True)
class HardwareNodeSpec:
    name: str
    num_gpus: int
    hbm_per_gpu_gb: float
    hbm_bw_gbps_per_gpu: float
    gpu_fp8_tflops: float
    gpu_compute_util: float  # sustained MFU for prefill
    num_kvc_cards: int
    kvc_ddr5_gb_per_card: float
    kvc_ddr5_peak_gbps: float
    kvc_ddr5_eff: float
    kvc_pcie6_uni_gbps: float
    kvc_pcie6_eff: float
    kvc_ucie_uni_gbps: float
    kvc_qce_gbps: float
    kvc_rdma_uni_gbps: float
    kvc_rdma_eff: float
    kvc_nvmeof_gbps: float
    kvc_sram_mb: float
    # Latencies in microseconds
    lat_ucie_us: float = 0.002
    lat_pcie6_us: float = 1.6
    lat_ddr5_us: float = 0.065
    lat_rdma_us: float = 3.5
    lat_nvmeof_us: float = 65.0
    lat_qce_us: float = 0.003
    lat_mmu_us: float = 0.002

    @property
    def total_hbm_gb(self) -> float:
        return self.num_gpus * self.hbm_per_gpu_gb

    @property
    def total_kvc_raw_ddr_gb(self) -> float:
        return self.num_kvc_cards * self.kvc_ddr5_gb_per_card

    @property
    def node_fp8_tflops_eff(self) -> float:
        return self.num_gpus * self.gpu_fp8_tflops * self.gpu_compute_util

    @property
    def total_pcie_eff_gbps(self) -> float:
        return self.num_kvc_cards * self.kvc_pcie6_uni_gbps * self.kvc_pcie6_eff

    @property
    def total_ddr_eff_gbps(self) -> float:
        return self.num_kvc_cards * self.kvc_ddr5_peak_gbps * self.kvc_ddr5_eff

    @property
    def total_rdma_eff_gbps(self) -> float:
        return self.num_kvc_cards * self.kvc_rdma_uni_gbps * self.kvc_rdma_eff


ANCHOR_MODELS: Dict[str, LLMModelProfile] = {
    "deepseek-v3-mla": LLMModelProfile(
        name="DeepSeek-V3 (671B MoE, MLA)",
        short_id="deepseek-v3-mla",
        attn_type="MLA",
        num_layers=61,
        full_attn_layers=61,
        kv_heads=1,
        head_dim=576,
        mla_dc=512,
        mla_dr=64,
        active_params_b=37.0,
        total_params_b=671.0,
        weight_bytes_per_param=1.0,  # FP8 native
    ),
    "qwen3-72b-gqa": LLMModelProfile(
        name="Qwen3-72B (Dense, GQA)",
        short_id="qwen3-72b-gqa",
        attn_type="GQA",
        num_layers=80,
        full_attn_layers=80,
        kv_heads=8,
        head_dim=128,
        active_params_b=72.0,
        total_params_b=72.0,
        weight_bytes_per_param=2.0,  # BF16 standard serving (144 GB across TP8)
    ),
    "qwen3-235b-moe": LLMModelProfile(
        name="Qwen3-235B-A22B (MoE, GQA)",
        short_id="qwen3-235b-moe",
        attn_type="GQA",
        num_layers=94,
        full_attn_layers=94,
        kv_heads=4,
        head_dim=128,
        active_params_b=22.0,
        total_params_b=235.0,
        weight_bytes_per_param=1.0,  # FP8 weights
    ),
    "hybrid-linear-full-70b": LLMModelProfile(
        name="Hybrid-Linear+Full 70B (48 Lin + 16 GQA)",
        short_id="hybrid-linear-full-70b",
        attn_type="HYBRID",
        num_layers=64,
        full_attn_layers=16,
        kv_heads=4,
        head_dim=256,
        hybrid_fixed_state_bytes=int(1.6 * 1024 * 1024),
        active_params_b=70.0,
        total_params_b=70.0,
        weight_bytes_per_param=1.0,
    ),
    "qwen3-72b-sparse-nsa": LLMModelProfile(
        name="Qwen3-72B Sparse (NSA/Quest Top-6.25%)",
        short_id="qwen3-72b-sparse-nsa",
        attn_type="SPARSE_GQA",
        num_layers=80,
        full_attn_layers=80,
        kv_heads=8,
        head_dim=128,
        sparse_keep_ratio=0.0625,  # 256/4096 blocks selected by L2 NDP
        active_params_b=72.0,
        total_params_b=72.0,
        weight_bytes_per_param=2.0,
    ),
}


BASELINE_8XH200 = HardwareNodeSpec(
    name="Baseline 8xH200 SXM (Pure HBM3E)",
    num_gpus=8,
    hbm_per_gpu_gb=141.0,
    hbm_bw_gbps_per_gpu=4800.0,
    gpu_fp8_tflops=1979.0,
    gpu_compute_util=0.52,
    num_kvc_cards=0,
    kvc_ddr5_gb_per_card=0.0,
    kvc_ddr5_peak_gbps=0.0,
    kvc_ddr5_eff=0.0,
    kvc_pcie6_uni_gbps=0.0,
    kvc_pcie6_eff=0.0,
    kvc_ucie_uni_gbps=0.0,
    kvc_qce_gbps=0.0,
    kvc_rdma_uni_gbps=0.0,
    kvc_rdma_eff=0.0,
    kvc_nvmeof_gbps=0.0,
    kvc_sram_mb=0.0,
)

KVC1000_NODE_2CARD = HardwareNodeSpec(
    name="8xH200 + 2x KVC-1000 (2 TB DDR5 + 1.6T RDMA + NVMe-oF)",
    num_gpus=8,
    hbm_per_gpu_gb=141.0,
    hbm_bw_gbps_per_gpu=4800.0,
    gpu_fp8_tflops=1979.0,
    gpu_compute_util=0.52,
    num_kvc_cards=2,
    kvc_ddr5_gb_per_card=1024.0,  # 8 x 128GB DDR5-6400 RDIMM per card (upgradable to 2TB)
    kvc_ddr5_peak_gbps=409.6,
    kvc_ddr5_eff=0.80,
    kvc_pcie6_uni_gbps=128.0,
    kvc_pcie6_eff=0.86,
    kvc_ucie_uni_gbps=256.0,
    kvc_qce_gbps=512.0,
    kvc_rdma_uni_gbps=100.0,  # 2x400GbE = 800 Gbps
    kvc_rdma_eff=0.92,
    kvc_nvmeof_gbps=72.0,
    kvc_sram_mb=64.0,
)
