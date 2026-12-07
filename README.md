# KVC-1000 (`kvcachechip`) — Dual-Chiplet Datacenter KVCache Offload & L2 Near-Data Accelerator

**KVC-1000** is an open hardware architecture, synthesizable SystemVerilog RTL subsystem, cycle/transaction-accurate PPA/TCO simulator, HW/SW co-design stack (with live Verilator RTL co-simulation), and offline interactive explorer for a **dual-chiplet datacenter KVCache offload chip** targeting long-context (32K–1M) and multi-turn Agent LLM inference.

> [中文 README](README.zh-CN.md) ·
> [Architecture Overview](docs/01-architecture-overview.md) ·
> [Chiplet & UCIe 2.0 Spec](docs/02-chiplet-packaging-ucie.md) ·
> [Multi-Attention & L2 NDP Spec](docs/03-multi-attention-memory-spec.md) ·
> [Online Quant/Compression Spec](docs/04-quant-compression-microarch.md) ·
> [ISA / CSR / RAS Spec](docs/05-isa-csr-protocol-ras.md) ·
> [3D CAD (.stl)](cad/kvc1000_dual_chiplet_3d.stl) ·
> [2D CAD (.dxf)](cad/kvc1000_package_floorplan.dxf) ·
> [Changelog](CHANGELOG.md)

---

## Silicon Package Renders & Engineering CAD

<p align="center">
  <img src="docs/assets/kvc1000_chiplet_render.jpg" alt="KVC-1000 Dual-Chiplet Silicon Package Render (TSMC N4 Main Die + TSMC N6 IO Chiplet + UCIe 2.0 2.5D Si-Bridge)" width="100%" />
</p>

| Dual-Chiplet Accelerator Card Cutaway (8× DDR5 + 2×400GbE OSFP + PCIe Gen6) | Millimeter-Scale CAD Blueprint & 2.5D Stackup Cross-Section |
| :---: | :---: |
| [![KVC-1000 PCIe Gen6 Card Render](docs/assets/kvc1000_card_render.jpg)](docs/assets/kvc1000_card_render.jpg) | [![KVC-1000 CAD Blueprint](docs/assets/kvc1000_cad_blueprint.jpg)](docs/assets/kvc1000_cad_blueprint.jpg) |

**Downloadable & Interactive CAD Artifacts** (generated deterministically by [`cad/generate_cad.py`](cad/generate_cad.py)):
- **Interactive 3D Package Mesh (STL)** — [`cad/kvc1000_dual_chiplet_3d.stl`](cad/kvc1000_dual_chiplet_3d.stl) *(GitHub native 3D preview · 45×45 mm FCBGA substrate, BGA array, N4 Main Die, N6 IO Chiplet, 2.5D UCIe Si-Bridge, stiffener ring, 24× MLCCs)*
- **2D Mechanical & Die Floorplan CAD (AutoCAD DXF R12)** — [`cad/kvc1000_package_floorplan.dxf`](cad/kvc1000_package_floorplan.dxf) *(millimeter units, layered macros + Section A-A stackup)*
- **Scalable Vector Blueprint (SVG)** — [`cad/kvc1000_cad_blueprint.svg`](cad/kvc1000_cad_blueprint.svg) · **High-DPI Blueprint (JPG)** — [`docs/assets/kvc1000_cad_blueprint.jpg`](docs/assets/kvc1000_cad_blueprint.jpg)

---

## Silicon Architecture at a Glance

| Subsystem | Die / Node | Target Specification |
| --- | --- | --- |
| **Main Die** | TSMC N4 (**218 mm²**, 132 W typ / 160 W max) | 8-ch DDR5-6400 + Hamming(72,64) SECDED ECC (512 GB–2 TB, **409.6 GB/s** peak), 64 MB On-Die SRAM, **800 Gbps** RoCEv2 RDMA NIC Offload Engine, Hardware **NVMe-oF** Initiator/Target Engine, 16-pipe **512 GB/s** Online Quant/Compress Engine (FP8-E4M3 / INT8 / INT4+Outlier / Zero-RLE), Multi-Attention PagedKV Radix MMU, **L2 Near-Data Engine** (Top-K Sparse Block Scorer + MLA `c_KV`/`k_R` Gather/Repack), 512-bit Coherent NoC + MMIO CSR/SQ/CQ |
| **IO Chiplet** | TSMC N6 (**88 mm²**, 43 W typ / 55 W max) | **UCIe 2.0** D2D Adapter & PHY (4×64L, **256 GB/s** uni / **512 GB/s** bi-dir, CRC-32 + Credit + Replay), PCIe Gen6 x16 + CXL 3.1 (`.io`/`.mem`/`.cache`, 128 GB/s uni), 2×400GbE PAM4 SerDes PHY + PCS; Main Die exposes dual UCIe ports for modular 2× IO Chiplet expansion (`KVC-1000X`) |
| **Card Envelope** | 2.5D Si-Bridge (306 mm² total silicon) | Standard FHFL PCIe Gen6 / OAM card, **205 W** typical active / **250 W** TDP (~273 W incl. 8×128 GB DDR5 RDIMMs) |
| **Native Attention Modes** | Hardware Layout + L2 NDP | `ATTN_GQA` (MHA/GQA/MQA), `ATTN_MLA` (DeepSeek latent-native `c_KV`+`k_R` with `k_R` FP8 protection), `ATTN_SWA_SINK` (ring-evict preserving pinned sinks), `ATTN_HYBRID_LIN` (auto-pinned fixed recurrent states + paged KV), `ATTN_SPARSE` (NSA/Quest block-summary Top-K scorer cutting cold-decode PCIe traffic 8–16×) |

```text
+---------------------------------------------------------------------------------+
|                         KVC-1000 DUAL-CHIPLET PACKAGE                           |
|                                                                                 |
|  +=========================================+      +==========================+  |
|  |         MAIN DIE (TSMC N4, 218 mm²)     |      | IO CHIPLET (N6, 88 mm²)  |  |
|  |  8x DDR5-6400 MC+ECC | 64MB On-Die SRAM |      |                          |  |
|  |  Multi-Attn Radix MMU | L2 NDP (TopK/MLA)|<====>| UCIe 2.0 D2D (256 GB/s)  |  |
|  |  512 GB/s Online Quant/Compress (QCE)   | UCIe |  +-> PCIe Gen6 / CXL 3.1 |  |
|  |  800G RoCEv2 RDMA NIC | NVMe-oF Offload | 2.0  |  +-> 2x400GbE PAM4 PHY   |  |
|  +=========================================+      +==========================+  |
+---------------------------------------------------------------------------------+
```

---

## Verified Acceptance Evidence (`./scripts/verify_all.sh`)

Every quantitative claim, RTL block, synthesis metric, and inference-framework integration flow is backed by deterministic tests and JSON reports under [`reports/`](reports/):

| Acceptance Gate | Verified Result | Evidence |
| --- | --- | --- |
| **Anchored Benchmarks (DeepSeek-V3 MLA & Qwen3-72B/235B GQA, 128K–1M)** | Effective KV Capacity **9.8×–21.8×** (gate ≥8×); Multi-turn TTFT **-77.4% to -90.3%** (gate ≥50%); 3-Yr \$/1M-token TCO **-75.4% to -89.9%** (gate ≥30%) | [`reports/sim_ppa_tco_report.json`](reports/sim_ppa_tco_report.json) |
| **Honest Non-Advantage Boundaries** | Explicitly flags short-context zero-reuse (`8K`, 0% hit: **-2.8%** TCO tax, HBM sufficient) and dense BF16 cold-DDR decode (`512K`: **-369.4%** PCIe6 bound; flips to **+85.7%** with Sparse NSA L2 NDP) | [`sim/simulator.py`](sim/simulator.py) |
| **Online Quantization Accuracy (Heavy-Tail Keys + Normal Values/MLA)** | FP8-E4M3 **0.999644** (≥0.998); INT8 **0.999979** (≥0.998); INT4+Outlier **0.998165–0.998768** (≥0.990) | `pytest sim/tests` (**12/12 PASS**) |
| **Verilator RTL Lint & 8-Suite Top-Level Verification** | `verilator --lint-only -Wall` **0 warnings**; **8/8 suites PASS** (11,151 cycles): 64/64 bit-exact golden quant vectors, all 5 attention modes + MLA `k_R` bypass + SWA-Sink evict, L2 NDP Top-K/MLA bit-exact, zero-host DDR5→RDMA→NVMe-oF migration, UCIe CRC wire fault replay recovery, DDR5 SECDED 1-bit CE + 2-bit UE+IRQ, 100-tx 35%-stall random stress with 0 deadlocks | [`reports/rtl_verify_report.json`](reports/rtl_verify_report.json) |
| **Yosys 0.33 Standard-Cell Synthesis (ABC `cmos2`)** | **8/8 RTL modules PASS**: `kv_quant_engine` 63.7 kGE (16-pipe +40% routing = **6.48 mm²** vs 16 mm² N4 budget), `kv_ndp_engine` 94.2 kGE, `kv_ucie_bridge` 24.1 kGE, full `kv_chip_top` RTL slice **175,840 cells / 33,515 FFs / ~682.5 kGE (~3.10 mm²)** | [`reports/rtl_synth_report.json`](reports/rtl_synth_report.json) |
| **HW/SW Stack & Live Verilator RTL Co-Simulation** | Python `KVChipDriver` + vLLM/SGLang/Mooncake-style `KVCacheOffloadConnector` pass **5/5** on both `SimBackend` and live compiled Verilator `kv_chip_top` with **100% bit-exact parity** | [`reports/sw_cosim_report.json`](reports/sw_cosim_report.json) |

---

## Repository Layout

```text
.
├── cad/           # Parametric millimeter CAD generator + DXF (R12), interactive 3D STL & vector SVG
├── docs/          # Review-grade architecture specs (01..05) & studio/CAD renders under docs/assets/
├── sim/           # Bit-exact golden models, multi-tier simulator, TSMC N4+N6 PPA/TCO model & tests
├── rtl/           # Synthesizable IEEE 1800-2017 SystemVerilog RTL (9 modules, Verilator -Wall & Yosys clean)
├── verif/         # Cycle-accurate DDR5+ECC/RDMA/NVMe-oF VIPs, 8-suite Verilator TB & live co-sim server
├── sw/            # Canonical ABI, KVChipDriver (Sim + live Verilator RTL), vLLM/Mooncake Connector & tests
├── web/           # Offline-ready interactive dual-chiplet floorplan & PPA/TCO/Roofline Explorer
├── scripts/       # Automated lint, verification, Yosys synthesis, and master 5-gate acceptance runner
└── reports/       # Deterministic JSON verification, synthesis, and benchmark evidence reports
```

---

## Quick Start

### Prerequisites (Ubuntu 24.04 / Debian)

```bash
sudo apt-get update && sudo apt-get install -y --no-install-recommends \
  verilator yosys iverilog python3-numpy python3-pytest
```

### Run Full 5-Gate Verification Suite

```bash
./scripts/verify_all.sh
```

### Open the Interactive Architecture & PPA/TCO Explorer

Open [`web/index.html`](web/index.html) directly in a browser (zero external CDN dependencies) or serve locally:

```bash
python3 -m http.server 8080 -d web
```

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
