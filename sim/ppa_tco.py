"""TSMC N4 + N6 Dual-Chiplet PPA (Area/Power/Yield/BOM) & 3-Year Datacenter TCO Model."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List
import math

from .simulator import SimulationResult


@dataclass(frozen=True)
class BlockPPA:
    name: str
    die: str  # "Main Die (N4)" or "IO Chiplet (N6)"
    area_mm2: float
    power_typ_w: float
    power_tdp_w: float
    notes: str


# Single Source of Truth matching docs/01, docs/02, docs/05
CHIP_BLOCK_PPA: List[BlockPPA] = [
    # Main Die (TSMC N4) = 218 mm2, 132 W typ / 160 W max
    BlockPPA("8x DDR5-6400 MC + PHY + ECC", "Main Die (N4)", 44.0, 34.0, 42.0, "409.6 GB/s peak, SECDED + Chipkill"),
    BlockPPA("On-Die SRAM (64 MB)", "Main Die (N4)", 36.0, 14.0, 18.0, "32MB staging + 16MB Radix/MMU + 16MB NDP"),
    BlockPPA("RDMA NIC Engine (800G RoCEv2)", "Main Die (N4)", 22.0, 12.0, 15.0, "64K QPs, DCQCN, GPUDirect RDMA offload"),
    BlockPPA("NVMe-oF Offload Engine", "Main Die (N4)", 12.0, 6.0, 8.0, "Hardware Initiator/Target capsule offload"),
    BlockPPA("Online Quant & Compress (16x pipes)", "Main Die (N4)", 16.0, 14.0, 17.0, "512 GB/s line-rate FP8/INT8/INT4+Outlier+RLE"),
    BlockPPA("Multi-Attn PagedKV MMU + Radix CAM", "Main Die (N4)", 18.0, 10.0, 12.0, "GQA/MLA/SWA+Sink/Hybrid/Sparse hardware dir"),
    BlockPPA("L2 Near-Data Engine (TopK + MLA)", "Main Die (N4)", 14.0, 8.0, 10.0, "328 GB/s sparse scorer + MLA gather/repack"),
    BlockPPA("512b NoC + 4x RV64 + CSR/CmdQ/RAS", "Main Die (N4)", 34.0, 26.0, 30.0, "1.2 TB/s mesh, SQ/CQ, thermal & RAS"),
    BlockPPA("UCIe 2.0 D2D Interface (Main Side)", "Main Die (N4)", 22.0, 8.0, 8.0, "2x4 UCIe-A x64 modules (scales to 2 IO dies)"),
    # IO Chiplet (TSMC N6) = 88 mm2, 43 W typ / 55 W max
    BlockPPA("UCIe 2.0 D2D Counterpart (IO Side)", "IO Chiplet (N6)", 20.0, 5.0, 7.0, "4x64L 256 GB/s uni / 512 GB/s bi-dir"),
    BlockPPA("PCIe Gen6 x16 + CXL 3.1 Ctrl/PHY", "IO Chiplet (N6)", 28.0, 16.0, 20.0, "128 GB/s uni, CXL .io/.mem/.cache"),
    BlockPPA("2x400GbE PAM4 SerDes PHY + PCS", "IO Chiplet (N6)", 26.0, 18.0, 23.0, "8x112G PAM4 SerDes + RS-FEC lossless RoCE"),
    BlockPPA("IO Control, PLL, Sideband & PMIC", "IO Chiplet (N6)", 14.0, 4.0, 5.0, "Clocking, SMBus/BMC, thermal sensors"),
]


def _murphy_yield(area_mm2: float, defect_density_per_cm2: float) -> float:
    """Murphy semiconductor yield model: Y = ((1 - exp(-A*D)) / (A*D))^2."""
    area_cm2 = area_mm2 / 100.0
    ad = area_cm2 * defect_density_per_cm2
    if ad <= 1e-9:
        return 1.0
    return ((1.0 - math.exp(-ad)) / ad) ** 2


def _gross_dies_per_300mm_wafer(area_mm2: float) -> int:
    """Standard 300mm wafer gross die estimate (with 3mm edge exclusion)."""
    r = 147.0
    return int((math.pi * r * r) / area_mm2 - (math.pi * 2.0 * r) / math.sqrt(2.0 * area_mm2))


def compute_chip_ppa_bom() -> Dict:
    main_blocks = [b for b in CHIP_BLOCK_PPA if "Main" in b.die]
    io_blocks = [b for b in CHIP_BLOCK_PPA if "IO" in b.die]

    main_area = sum(b.area_mm2 for b in main_blocks)
    io_area = sum(b.area_mm2 for b in io_blocks)
    total_area = main_area + io_area

    main_typ_w = sum(b.power_typ_w for b in main_blocks)
    main_tdp_w = sum(b.power_tdp_w for b in main_blocks)
    io_typ_w = sum(b.power_typ_w for b in io_blocks)
    io_tdp_w = sum(b.power_tdp_w for b in io_blocks)
    vrm_board_typ_w = 30.0
    vrm_board_tdp_w = 35.0
    card_typ_w = main_typ_w + io_typ_w + vrm_board_typ_w
    card_tdp_w = main_tdp_w + io_tdp_w + vrm_board_tdp_w
    # 8x 128GB DDR5-6400 RDIMMs (~8.5 W active each = 68 W system rail)
    dimm_rail_typ_w = 68.0

    # Wafer & packaging BOM estimate (2026 foundry pricing)
    n4_wafer_usd = 18000.0
    n6_wafer_usd = 11000.0
    main_yield = _murphy_yield(main_area, defect_density_per_cm2=0.09)
    io_yield = _murphy_yield(io_area, defect_density_per_cm2=0.07)
    main_gdw = _gross_dies_per_300mm_wafer(main_area)
    io_gdw = _gross_dies_per_300mm_wafer(io_area)

    main_kgd_usd = n4_wafer_usd / (main_gdw * main_yield)
    io_kgd_usd = n6_wafer_usd / (io_gdw * io_yield)
    pkg_25d_usd = 195.0  # 2.5D organic Si-bridge substrate + assembly + test
    pcb_vrm_cooler_usd = 280.0
    silicon_card_bom_usd = main_kgd_usd + io_kgd_usd + pkg_25d_usd + pcb_vrm_cooler_usd
    # 1 TB DDR5-6400 RDIMM (8 x 128GB @ ~$360/DIMM wholesale)
    ddr5_1tb_usd = 2880.0
    card_asp_with_1tb_usd = round(silicon_card_bom_usd * 2.0 + ddr5_1tb_usd, 0)

    return {
        "main_die_process": "TSMC N4",
        "io_chiplet_process": "TSMC N6",
        "package": "2.5D Organic Si-Bridge (UCIe 2.0, 45 um pitch)",
        "main_die_area_mm2": round(main_area, 1),
        "io_chiplet_area_mm2": round(io_area, 1),
        "total_silicon_area_mm2": round(total_area, 1),
        "main_die_yield_pct": round(main_yield * 100.0, 1),
        "io_chiplet_yield_pct": round(io_yield * 100.0, 1),
        "main_die_kgd_usd": round(main_kgd_usd, 1),
        "io_chiplet_kgd_usd": round(io_kgd_usd, 1),
        "card_silicon_bom_excl_dimm_usd": round(silicon_card_bom_usd, 1),
        "card_asp_with_1tb_ddr5_usd": card_asp_with_1tb_usd,
        "main_die_power_typ_w": round(main_typ_w, 1),
        "io_chiplet_power_typ_w": round(io_typ_w, 1),
        "card_vrm_board_power_typ_w": vrm_board_typ_w,
        "card_total_power_typ_w": round(card_typ_w, 1),
        "card_total_tdp_w": round(card_tdp_w, 1),
        "dimm_8x128gb_power_typ_w": dimm_rail_typ_w,
        "system_power_per_card_incl_dimm_w": round(card_typ_w + dimm_rail_typ_w, 1),
        "blocks": [asdict(b) for b in CHIP_BLOCK_PPA],
    }


def compute_tco_comparison(
    sim: SimulationResult,
    ppa: Dict,
    num_kvc_cards: int = 2,
    gpu_node_capex_usd: float = 300000.0,
    gpu_node_power_kw: float = 10.2,
    pue: float = 1.35,
    electricity_usd_per_kwh: float = 0.085,
    years: float = 3.0,
    utilization: float = 0.70,
) -> Dict:
    """Compute 3-year TCO ($/1M tokens) for Pure 8xH200 vs 8xH200 + 2x KVC-1000."""
    hours = years * 365.0 * 24.0
    rack_hosting_3yr_usd = 18000.0  # colocation/networking/maintenance overhead per node

    base_energy_usd = gpu_node_power_kw * pue * hours * electricity_usd_per_kwh
    base_3yr_usd = gpu_node_capex_usd + base_energy_usd + rack_hosting_3yr_usd

    kvc_capex_add_usd = num_kvc_cards * ppa["card_asp_with_1tb_ddr5_usd"]
    kvc_power_add_kw = num_kvc_cards * (ppa["system_power_per_card_incl_dimm_w"] / 1000.0)
    kvc_energy_usd = (gpu_node_power_kw + kvc_power_add_kw) * pue * hours * electricity_usd_per_kwh
    kvc_3yr_usd = gpu_node_capex_usd + kvc_capex_add_usd + kvc_energy_usd + rack_hosting_3yr_usd

    active_seconds = hours * 3600.0 * utilization
    base_mtokens = (sim.baseline_node_tps * active_seconds) / 1e6
    kvc_mtokens = (sim.kvc_node_tps * active_seconds) / 1e6

    base_usd_per_mtok = base_3yr_usd / max(base_mtokens, 1e-9)
    kvc_usd_per_mtok = kvc_3yr_usd / max(kvc_mtokens, 1e-9)
    tco_reduction_pct = 100.0 * (base_usd_per_mtok - kvc_usd_per_mtok) / max(base_usd_per_mtok, 1e-9)

    # Effective $/TB of KVCache capacity
    base_usd_per_tb_kv = gpu_node_capex_usd / max(sim.usable_hbm_kv_gb / 1024.0, 1e-6)
    kvc_marginal_usd_per_eff_tb = kvc_capex_add_usd / max(
        (sim.kvc_effective_kv_gb - sim.usable_hbm_kv_gb) / 1024.0, 1e-6
    )

    return {
        "scenario_id": sim.scenario_id,
        "baseline_node_3yr_usd": round(base_3yr_usd, 0),
        "kvc_node_3yr_usd": round(kvc_3yr_usd, 0),
        "kvc_node_cost_overhead_pct": round(100.0 * (kvc_3yr_usd - base_3yr_usd) / base_3yr_usd, 2),
        "baseline_usd_per_1m_tokens": round(base_usd_per_mtok, 4),
        "kvc_usd_per_1m_tokens": round(kvc_usd_per_mtok, 4),
        "tco_reduction_pct": round(tco_reduction_pct, 2),
        "baseline_capex_usd_per_tb_kv": round(base_usd_per_tb_kv, 0),
        "kvc_marginal_usd_per_eff_tb_kv": round(kvc_marginal_usd_per_eff_tb, 0),
    }
