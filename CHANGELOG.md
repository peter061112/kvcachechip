# Changelog

All notable changes to **KVC-1000 (`kvcachechip`)** are documented in this file.

## [0.1.0] - 2026-12-07

### Added
- **Dual-Chiplet Silicon Architecture Specification (`docs/01`–`05`)**:
  - TSMC N4 Main Die (218 mm², 132 W typ / 160 W max) + TSMC N6 IO Chiplet (88 mm², 43 W typ / 55 W max) connected over 2.5D Si-Bridge UCIe 2.0 (256 GB/s uni / 512 GB/s bi-dir); 205 W typ / 250 W TDP PCIe Gen6 / OAM card.
  - 8-channel DDR5-6400 + SECDED ECC (512 GB–2 TB, 409.6 GB/s peak), 64 MB On-Die SRAM, 800 Gbps RoCEv2 RDMA NIC offload, NVMe-oF Initiator/Target offload, 512 GB/s Online Quantization & Compression Engine, Multi-Attention PagedKV Radix MMU, and L2 Near-Data Top-K Sparse Scorer + MLA Gather/Repack engine.
  - Native 5-mode attention support: `ATTN_GQA` (MHA/GQA/MQA), `ATTN_MLA` (DeepSeek `c_KV`+`k_R`), `ATTN_SWA_SINK` (Sliding Window + Sink), `ATTN_HYBRID_LIN` (Hybrid Linear/SSM + Full Attention), and `ATTN_SPARSE` (NSA/Quest Top-K).
- **Bit-Exact Golden Models, Cycle/Transaction Simulator & PPA/TCO Suite (`sim/`)**:
  - Anchored benchmarks across DeepSeek-V3 (MLA), Qwen3-72B (GQA), Qwen3-235B-A22B (MoE), Hybrid Linear+Full, and Sparse NSA from 32K–1M context, plus explicit non-advantage boundary disclosure (8K zero-reuse and dense cold-DDR decode).
- **Synthesizable IEEE 1800-2017 SystemVerilog RTL & Verification Gate (`rtl/`, `verif/`)**:
  - 9 synthesizable modules (`kv_pkg`, `kv_ecc_secded`, `kv_quant_engine`, `kv_radix_mmu`, `kv_ndp_engine`, `kv_ucie_bridge`, `kv_csr_cmdq`, `kv_tiered_dma`, `kv_chip_top`).
  - Zero-warning `verilator --lint-only -Wall`, 8-suite Verilator C++ testbench (11,151 cycles, 64/64 golden bit-exact beats, UCIe CRC replay recovery, DDR5 SECDED 1-bit CE & 2-bit UE+IRQ, 100-tx 35%-stall random stress), and Yosys 0.33 ABC standard-cell synthesis across all modules.
- **HW/SW Co-Design Stack & Live Verilator RTL Co-Simulation (`sw/`)**:
  - Canonical ABI (`abi.py`), user-space `KVChipDriver` (`SimBackend` + live `VerilatorBackend`), and vLLM/SGLang/Mooncake-style `KVCacheOffloadConnector` verified with 100% bit-exact parity against live RTL.
- **Offline Interactive Architecture & PPA/TCO Explorer (`web/`)**:
  - Zero-CDN interactive dual-chiplet floorplan inspector, live parameter-sweep PPA/TCO/Roofline simulator, benchmark matrix, and live verification scorecard.
