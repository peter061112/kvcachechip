# 01. KVC-1000 Architecture Overview & System Trade-off Analysis

## 1. Executive Summary

**KVC-1000** is a datacenter dual-chiplet **KVCache Offload, Memory/Network/Storage Pooling, and L2 Near-Data Acceleration ASIC** built for long-context (32K–1M tokens) and multi-turn Agent LLM inference.

Modern datacenter inference clusters suffer from a severe structural mismatch:
1. **The HBM Capacity Wall**: High-end GPUs (H200 141 GB, B200 192 GB HBM3E) cost \$25k–\$40k/card primarily for FLOPs and ultra-expensive HBM stacks. Storing long-context multi-turn Agent KVCache (e.g., 128K–1M tokens × dozens of concurrent sessions) consumes HBM capacity that forces either aggressive batch-size reduction, KV recomputation (burning prefill FLOPs and destroying TTFT), or over-provisioning GPUs purely for memory.
2. **Host-CPU / Software Offload Bottlenecks**: Software KV offloading frameworks (LMCache, Mooncake, vLLM OffloadConnector) route KV traffic through host CPUs, generic NICs, and PCIe switches. Host CPU cores saturate on software prefix hashing, online FP8/INT4 quantization/dequantization, scatter-gather page packing, and RDMA/NVMe-oF protocol orchestration, adding multi-millisecond tail latency and burning 40–80 W of host CPU power per card.
3. **Attention Mechanism Proliferation**: Production LLM fleets no longer run only MHA/GQA. A single inference cluster serves **GQA** (Qwen3-72B/235B), **MLA** (DeepSeek-V3/R1 compressed latent `c_KV` + decoupled `k_R`), **Sliding Window + Attention Sink** (SWA), **Hybrid Linear/SSM + Full Attention** (Qwen3.5/Jamba/MiniMax-style mixed recurrent states + paged KV), and **Block-Sparse Attention** (NSA / Quest / DeepSeek Sparse Attention). Generic CXL memory expanders or dumb NICs are blind to these layouts and force full uncompressed KV round-trips over PCIe/network.

**KVC-1000 solves this** with a purpose-built dual-chiplet accelerator card (150–250 W TDP, standard FHFL PCIe Gen6 / OAM form factor) that disaggregates KVCache capacity, compression, cross-node pooling, SSD tiering, and lightweight near-data sparse selection / MLA gather from GPU HBM.

---

## 2. Top-Level Chip Specification

| Parameter | KVC-1000 (Standard 1×IO SKU) | KVC-1000X (Dual-IO Expansion SKU) |
| --- | --- | --- |
| **Die Partition** | 1× Main Die (TSMC N4) + 1× IO Chiplet (TSMC N6) | 1× Main Die (TSMC N4) + 2× IO Chiplets (TSMC N6) |
| **Silicon Area** | 218 mm² (Main) + 88 mm² (IO) = **306 mm²** | 218 mm² + 2×88 mm² = **394 mm²** |
| **Package / D2D** | 2.5D Si-Bridge (EMIB / CoWoS-L), UCIe 2.0 (4×64-lane) | 2.5D Si-Bridge, UCIe 2.0 (8×64-lane across 2 IO dies) |
| **Intra-Package BW** | 256 GB/s uni / 512 GB/s bi-dir (<2 ns latency) | 512 GB/s uni / 1,024 GB/s bi-dir |
| **Local Memory** | 8-ch DDR5-6400 w/ SECDED+Chipkill, 512 GB–2 TB | 8-ch DDR5-6400 w/ SECDED+Chipkill, 512 GB–2 TB |
| **Local Memory BW** | **409.6 GB/s** peak (~328 GB/s sustained @ 80% eff) | **409.6 GB/s** peak (~328 GB/s sustained @ 80% eff) |
| **On-Die SRAM** | 64 MB (32 MB Staging + 16 MB Radix/MMU + 16 MB NDP) | 64 MB |
| **Host / GPU Link** | PCIe Gen6 x16 + CXL 3.1 (`.io/.mem/.cache`), 128 GB/s uni | 2× PCIe Gen6 x16 / CXL 3.1 (256 GB/s uni) |
| **Network (RDMA)** | 2×400GbE = **800 Gbps** RoCEv2 + GPUDirect RDMA | 4×400GbE = **1.6 Tbps** RoCEv2 + GPUDirect RDMA |
| **Storage Tier** | Hardware **NVMe-oF** (Initiator & Target over RDMA/TCP) | Hardware **NVMe-oF** (Initiator & Target) |
| **Quant/Compress** | 16× pipes @ 1 GHz = **512 GB/s** (FP8/INT8/INT4+Outlier+RLE) | 512 GB/s |
| **Attention Support** | **L2**: GQA/MHA/MQA, MLA, SWA+Sink, Hybrid, Sparse + Top-K Scorer & MLA Gather/Repack | Same |
| **Power Envelope** | **205 W** typical active / **250 W** TDP | 265 W typical / 315 W TDP |
| **Target Card BOM / ASP** | ~\$1,450 silicon+card BOM (excl. DIMMs) / ~\$5,800 ASP w/ 1 TB DDR5 | ~\$7,600 ASP w/ 1 TB DDR5 |

---

## 3. System Block Diagram

```text
+---------------------------------------------------------------------------------------------------+
|                                   KVC-1000 DUAL-CHIPLET PACKAGE                                   |
|                                                                                                   |
|  +==============================================================+     +========================+  |
|  |                    MAIN DIE (TSMC N4, 218 mm2)               |     | IO CHIPLET (TSMC N6,   |  |
|  |                                                              |     |          88 mm2)       |  |
|  |  +----------------------+   +-----------------------------+  |     |                        |  |
|  |  | Control Plane & RAS  |   | Multi-Attention PagedKV MMU |  |     |  +------------------+  |  |
|  |  | - 4x RV64 Mgmt Cores |   | - Radix Prefix Hash CAM     |  |     |  | UCIe 2.0 D2D     |  |  |
|  |  | - MMIO CSR & SQ/CQ   |<->| - GQA/MLA/SWA/Hybrid/Sparse |  |     |  | Adapter & PHY    |  |  |
|  |  | - ECC/Thermal/Perf   |   | - LRU + Sink Ring Evictor   |  |     |  | (4x64L, 256GB/s) |  |  |
|  |  +----------+-----------+   +--------------+--------------+  |     |  +---+----------+---+  |  |
|  |             |                              |                 |     |      |          |      |  |
|  |  +----------v------------------------------v--------------+  |     |      |          |      |  |
|  |  |          512-bit Coherent NoC Crossbar (1.2 TB/s)      |<-+=====+======+          |      |  |
|  |  +----+-------------+--------------+-------------+--------+  |UCIe |  (PCIe/CXL   (Stream   |  |
|  |       |             |              |             |           |2.0  |   Tunnel)    Tunnel)   |  |
|  |  +----v-----+ +-----v-------+ +----v------+ +----v--------+  |256  |      |          |      |  |
|  |  | Online   | | L2 Near-Data| | Tiered    | | On-Die SRAM |  |GB/s | +----v----+ +---v----+ |  |
|  |  | Quant &  | | Attention   | | DMA & QoS | | 64 MB       |  |uni  | | PCIe G6 | | 2x400G | |  |
|  |  | Compress | | Support NDP | | Scheduler | | Staging/Tag |  |<====+>| x16 +   | | PAM4   | |  |
|  |  | (512GB/s)| | TopK + MLA  | |           | |             |  |     | | CXL 3.1 | | SerDes | |  |
|  |  +----+-----+ +-----+-------+ +--+--+--+--+ +-------------+  |     | | Ctrl+PHY| | PHY+PCS| |  |
|  |       |             |            |  |  |                     |     | +----+----+ +---+----+ |  |
|  |       +------+------+            |  |  +------------------+  |     +======|==========|======+  |
|  |              |                   |  |                     |  |            |          |         |
|  |        +-----v------------+  +---v--v------+   +----------v--+            v          v         |
|  |        | 8x DDR5-6400 MC  |  | RoCEv2 RDMA |   | NVMe-oF     |       Host / GPU   2x400GbE     |
|  |        | + SECDED ECC     |  | NIC Engine  |   | Offload Eng |       PCIe6 / CXL  RDMA/NVMe-oF |
|  |        | (409.6 GB/s)     |  | (800G MAC)  |   | (Init/Tgt)  |       Fabric       Network      |
|  |        +--------+---------+  +------+------+   +------+------+                                 |
|  +=================|===================|=================|======+                                 |
|                    v                   +--------+--------+ (routed via UCIe Streaming -> SerDes)  |
|         8x DDR5 RDIMMs (512GB - 2TB)                                                              |
+---------------------------------------------------------------------------------------------------+
```

### Deployment Topology in an 8×GPU Inference Node

In a standard 8×H200/B200 server, **1–2 KVC-1000 cards** sit on the PCIe Gen6 / CXL root fabric alongside the GPU NVLink/PCIe switches, and connect directly into the 400GbE/800GbE backend RoCEv2 fabric:
- **Intra-Node (Tier 1 → Tier 2)**: GPU HBM3E spills/restores KV blocks over GPUDirect PCIe Gen6 / CXL 3.1 (128 GB/s uni per card) or GPUDirect RDMA into KVC-1000's 1–2 TB DDR5 pool (effective 3–4 TB with INT4/FP8 online compression).
- **Cluster Pool (Tier 2 → Tier 3)**: Multiple KVC-1000 cards across Prefill and Decode nodes form a **zero-CPU distributed KV Pool** over 800 Gbps RoCEv2 RDMA (replacing CPU-bound Mooncake Transfer Engine data-plane).
- **Cold Persistent Tier (Tier 3 → Tier 4)**: Multi-hour Agent sessions, shared RAG corpora, and system-prompt trees spill asynchronously via hardware **NVMe-oF Initiator** to remote NVMe JBOFs (100+ TB per rack) without consuming a single Host CPU core.

---

## 4. Honest Architecture Trade-off Analysis vs. Competing Approaches

A credible silicon architecture must state clearly **where it wins and where it loses**.

| Dimension | Pure HBM3E GPU Cluster | Host CPU + CXL 3.1 Expander | Software Mooncake / LMCache (CPU+NIC+NVMe) | Full Compute-in-Memory Decode ASIC (L3) | **KVC-1000 (L2 Dual-Chiplet)** |
| --- | --- | --- | --- | --- | --- |
| **KV Capacity / Node** | 1.1–1.5 TB (shared w/ weights; ~0.4–0.6 TB usable KV) | 2–4 TB (uncompressed) | 1–2 TB DRAM + SSD | 256–512 GB SRAM/HBM | **1–2 TB DDR5 × 2–3.6× quant = 3.5–7 TB effective + 100 TB NVMe-oF** |
| **Local Bandwidth** | 4.8–8 TB/s per GPU | 64–128 GB/s per CXL link | ~60–100 GB/s (CPU memcpy + PCIe contention) | 1–4 TB/s | **409.6 GB/s DDR5** + **128 GB/s PCIe6** + **100 GB/s RDMA** |
| **Online Quant / Compress** | Consumes GPU SM cycles | None (host CPU burn) | Host CPU bottleneck (<15 GB/s/core) | Fixed to ASIC dtype | **512 GB/s zero-GPU-cost hardware pipeline (FP8/INT8/INT4+Outlier)** |
| **Multi-Attention Agility** | Full software flexibility | Layout-blind (raw bytes) | Software flexible, high CPU overhead | Rigid (hard to adapt to new MLA/Hybrid/Sparse ops) | **Hardware-native GQA/MLA/SWA/Hybrid/Sparse + L2 Top-K/MLA NDP** |
| **Cost per Effective TB KV** | **~\$180k–\$350k / TB** | ~\$8k–\$12k / TB | ~\$10k–\$15k / TB (+ CPU core tax) | ~\$40k–\$80k / TB | **~\$1.8k–\$3.2k / TB** (with INT4/FP8 compression) |
| **Risk & Complexity** | Baseline (proven) | Low silicon risk | Zero tape-out risk | Very high SW compiler + tape-out risk | Moderate silicon risk (standard N4+N6 chiplets, thin SW connector) |

### Explicit Non-Advantage / Break-Even Boundaries (Where KVC-1000 Does NOT Win)

1. **Short-Context, Zero-Prefix-Hit Batch-1 Requests (<16K context, 0% prefix reuse)**:
   - When total active KVCache easily fits inside GPU HBM alongside weights and prefixes are never reused, offloading over PCIe6/RDMA adds transfer latency (~10–40 μs) with zero capacity or TTFT benefit. In this regime, KV must remain 100% resident in GPU HBM (KVC-1000 sits in bypass/idle).
2. **Dense Full-Attention Decode Streaming From Cold DDR Every Token Without Sparsity or High Batch Overlap**:
   - A single KVC-1000 card delivers ~328 GB/s sustained DDR5 bandwidth and ~110 GB/s sustained PCIe6 egress—roughly **1/15th–1/40th** of an H200/B200 HBM stack (4.8–8 TB/s). If a workload attempts to stream *100% dense, uncompressed* 512K KV across PCIe on every single decode step for a single low-batch request, TPOT will be PCIe-bound.
   - **How KVC-1000 resolves this**:
     - For **Multi-turn Prefill/TTFT**: Loading cached KV over 110 GB/s PCIe6 (effective **220–380 GB/s** after FP8/INT4 compression) is **5×–25× faster** than recomputing 128K–1M prefill attention FLOPs on GPU!
     - For **Sparse Attention Decode (NSA / Quest / DSA)**: KVC-1000's **L2 Top-K Block Scorer** scans block summaries locally at 328 GB/s DDR5 rate and ships only the **Top-6% to Top-12%** relevant KV blocks over PCIe, restoring GPU-class TPOT!
     - For **DeepSeek MLA**: Storing native `c_KV` + `k_R` (576 elems/tok vs 8,192+ in expanded MHA) cuts transferred bytes by **~14–18×**, making even dense MLA decode offload viable over PCIe6/RDMA!
3. **Pure Compute-Bound Prefill With Unique Prompts & No Multi-Turn Follow-up**:
   - Single-shot summarization with zero future reuse gains nothing from writing KV to DDR/NVMe-oF; the driver marks `FLAG_NO_OFFLOAD` to avoid wasting DDR/PCIe bandwidth.

---

## 5. Verification & Acceptance Criteria Alignment

Every quantitative claim in this specification is backed by executable artifacts in this repository:
- **PPA & TCO Model** (`sim/ppa_tco.py`, `sim/simulator.py`): Reproducible cycle/transaction simulation proving ≥8× effective KV capacity, ≥50% prefix-hit TTFT reduction, and ≥30% $/token TCO reduction on DeepSeek-V3 (MLA) and Qwen3-72B/235B (GQA) at 128K–1M context, plus automated break-even boundary flags.
- **Bit-Exact Golden + RTL Gate** (`sim/golden.py`, `rtl/`, `verif/`): Verilator `-Wall` clean SystemVerilog RTL covering CSR/CmdQ, Multi-Attention Radix MMU, Online Quantizer (FP8/INT8/INT4+Outlier), L2 NDP Top-K/MLA engine, Tiered DMA + SECDED ECC, and UCIe 2.0 CRC/Retry Bridge; Yosys synthesis gate-count report; 100% bit-exact match with Python golden models.
- **HW/SW End-to-End Stack** (`sw/`): Driver + vLLM/Mooncake-style `KVCacheOffloadConnector` executing real multi-turn Agent KV offload/restore/sparse-fetch workflows against both fast software emulation and **live Verilator RTL co-simulation**.
