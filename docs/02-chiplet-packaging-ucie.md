# 02. Dual-Chiplet Partitioning, 2.5D Packaging & UCIe 2.0 Interconnect Spec

## 1. Rationale for Dual-Chiplet (N4 Main Die + N6 IO Chiplet) Split

High-speed analog PHYs (PCIe Gen6 64 GT/s PAM4, 112G/224G Ethernet PAM4 SerDes) scale poorly in area and cost below 6nm/7nm, while high-density SRAM, wide hardware pipelines (512 GB/s Quantization, Radix CAM, L2 NDP vector units), and RDMA/NVMe-oF protocol state machines benefit strongly from 4nm logic/SRAM density.

Partitioning KVC-1000 into an **N4 Main Die** and a **modular N6 IO Chiplet** yields three concrete engineering wins:
1. **Wafer Yield & Cost Optimization**: Keeping the Main Die at **218 mm²** (well below the 858 mm² reticle limit) preserves >82% known-good-die (KGD) yield on N4, while moving 54 mm² of analog-heavy PCIe6/CXL/800G SerDes PHYs onto cheaper N6 (~40% lower wafer cost/mm²).
2. **Modular Port Expansion (SKU Reuse)**: The Main Die exposes **two** symmetric UCIe 2.0 D2D interfaces (`UCIe_PORT_0` and `UCIe_PORT_1`). Attaching **1× IO Chiplet** creates the 205 W `KVC-1000` (PCIe6 x16 + 800GbE); attaching **2× IO Chiplets** creates the `KVC-1000X` (2× PCIe6 x16 + 1.6TbE) with zero Main Die respin.
3. **Protocol Evolution Independence**: Upgrading external SerDes (e.g., 112G → 224G PAM4, or swapping PCIe/CXL for UALink/optical engine) requires spinning only the smaller 88 mm² N6 IO Chiplet.

---

## 2. Functional & Physical Boundary Partition

| Block / Interface | Main Die (TSMC N4, 218 mm²) | IO Chiplet (TSMC N6, 88 mm²) | Boundary Justification |
| --- | --- | --- | --- |
| **DDR5-6400 Controllers & PHYs (8 ch)** | **Yes** (44 mm², North/South edges) | No | Lowest possible latency (~65 ns) to L2 NDP, Radix MMU, and Quantization pipelines; avoids burning UCIe bandwidth on local DDR traffic |
| **On-Die SRAM (64 MB)** | **Yes** (36 mm²) | Small skid/replay buffers only (~2 MB) | High-density N4 HD-SRAM bitcells |
| **RDMA NIC Protocol Engine (RoCEv2)** | **Yes** (22 mm²: QP tables, DCQCN, scatter-gather DMA) | **No** (MAC/PCS + PAM4 PHY only) | Keeps QP state & zero-copy memory registration directly adjacent to PagedKV MMU & DDR5 |
| **NVMe-oF Offload Engine** | **Yes** (12 mm²: Capsule builder, SQ/CQ, tier striping) | No (shares 800G Ethernet PHY) | Unified data-plane with RDMA engine; zero extra pins |
| **Online Quantization & Compression** | **Yes** (16 mm²) | No | Runs inline between NoC, DDR5, RDMA, and UCIe |
| **Multi-Attention Radix MMU & L2 NDP** | **Yes** (32 mm²) | No | Requires direct high-BW access to DDR5 + SRAM |
| **PCIe Gen6 x16 + CXL 3.1 Ctrl & PHY** | Logic Endpoint / CXL.mem Home Agent | **Yes** (28 mm²: Link/Transaction/PHY) | Analog PAM4 PHY scales better on N6 |
| **2×400GbE (800G) Ethernet SerDes PHY** | RDMA/NVMe-oF Upper MAC/Transport | **Yes** (26 mm²: 8×112G PAM4 SerDes + RS-FEC + PCS) | Analog SerDes isolated from N4 logic noise |
| **UCIe 2.0 D2D Interface** | **Yes** (22 mm², 2×4 modules) | **Yes** (20 mm², 4 modules) | High-density die-to-die shoreline bridge |

---

## 3. Floorplan & Packaging Specification

```text
                North Edge: DDR5 Ch0-Ch3 (4x 64b+8b ECC)
        +----------------------------------------------+
        |  DDR5 MC/PHY Ch0 | Ch1 | Ch2 | Ch3           |
        +----------------------------------------------+
  West  | 64 MB SRAM   | Multi-Attn Radix MMU & L2 NDP |  East Edge:
  Edge: | Staging/Tags |                               |  UCIe 2.0 Shoreline
  DDR5  +--------------+-------------------------------+  (2.5D Si-Bridge)
  Ch4-5 | Online Quant/Compress (16 pipes) | NoC Mesh  |===[UCIe Port 0]==+
        +----------------------------------+-----------+                  |
        | RDMA NIC (RoCEv2) | NVMe-oF Eng  | RV64/CSR  |===[UCIe Port 1]  |
        +----------------------------------------------+   (opt. 2nd IO)  |
        |  DDR5 MC/PHY Ch6 | Ch7  (South Edge)         |                  |
        +----------------------------------------------+                  |
                          MAIN DIE (N4, ~14.5 x 15.0 mm)                  |
                                                                          v
                                                       +---------------------------+
                                                       | UCIe 2.0 D2D (4x64 lanes) |
                                                       +---------------------------+
                                                       | PCIe Gen6 x16 / CXL 3.1   |-> Host/GPU
                                                       | Controller + PAM4 PHY     |
                                                       +---------------------------+
                                                       | 2x400GbE SerDes PHY + PCS |-> OSFP/QSFP-DD
                                                       +---------------------------+
                                                        IO CHIPLET (N6, ~8.0 x 11.0 mm)
```

- **Packaging Technology**: 2.5D Organic Substrate with embedded Silicon Bridges (CoWoS-L / EMIB class), bump pitch **45 μm** across UCIe shoreline.
- **UCIe Shoreline Density**: 4× UCIe-A ×64 modules at **32 GT/s/lane** = 4 × 64 × 32 Gbps = **8.192 Tbps raw** → ~**256 GB/s usable payload unidirectional** (512 GB/s bidirectional) after 256B flit headers, CRC, and framing overhead.
- **Link Oversubscription Margin**: IO Chiplet external peak is `128 GB/s (PCIe6 x16) + 100 GB/s (2×400GbE) = 228 GB/s` unidirectional, comfortably below the **256 GB/s** UCIe payload ceiling (**1.12× headroom**, zero D2D bottleneck even under simultaneous full-rate PCIe6 + 800GbE bidirectional saturation).
- **Energy Efficiency**: 0.42 pJ/bit across UCIe-A bridge → **~1.7 W** bidirectional at 50% typical utilization (3.4 W peak).

---

## 4. UCIe 2.0 Protocol Stack & RTL Adapter Specification (`rtl/kv_ucie_bridge.sv`)

KVC-1000 utilizes **UCIe 2.0 Multi-Protocol Multiplexing** over two virtual channels mapped onto the Die-to-Die Adapter (FDI/RDI):

| Virtual Channel | UCIe Protocol Mode | Traffic Carried | Ordering & QoS |
| --- | --- | --- | --- |
| **VC0 (Control/MMIO)** | UCIe PCIe / CXL.io | CSR reads/writes, SQ/CQ doorbell rings, MSI-X interrupts | Strict ordering, highest priority |
| **VC1 (Host KV Bulk)** | UCIe CXL.mem / PCIe DMA | GPU/Host ↔ Main Die KV page burst transfers | Credit-based, relaxed ordering |
| **VC2 (Net/Storage Stream)** | UCIe Streaming Protocol | Main Die RDMA NIC & NVMe-oF engines ↔ IO Chiplet 800G Ethernet MAC/PCS | Lossless PFC-mapped credits, isolated from VC1 head-of-line blocking |
| **VC3 (Sideband/RAS)** | UCIe Sideband | Link training, thermal alert, ECC fatal interrupt escalation, clock gating | Dedicated low-speed always-on channel |

### Flit Framing, Credit Flow Control & CRC-32 Replay/Retry Protocol

In `rtl/kv_ucie_bridge.sv`, every flit transmitted between Main Die and IO Chiplet follows a deterministic hardware framing contract:

```text
Flit Word (RTL 128-bit scaled model of 256B UCIe Flit):
+---------+----------+----------+------------------------------------------+----------+
| [127:120]| [119:112]| [111:96] |                 [95:32]                  |  [31:0]  |
|  VC_ID  |  SEQ_NUM | CRED_ACK |              PAYLOAD (64b)               |  CRC-32  |
+---------+----------+----------+------------------------------------------+----------+
```

1. **Credit-Based Flow Control**:
   - The transmitter maintains `tx_credits` initialized to the receiver's RX FIFO depth (`CREDIT_INIT = 8`).
   - A flit can only enter the physical D2D link when `tx_credits > 0` and the Replay Buffer has free slots, guaranteeing **zero buffer overflow and deadlock-free backpressure** across the chiplet boundary.
   - The receiver returns freed credits piggybacked on reverse-direction flits or dedicated credit-return control flits.
2. **IEEE 802.3 CRC-32 & Hardware Replay/Retry (`Retry Buffer`)**:
   - Every transmitted flit computes a hardware **CRC-32 (polynomial `0x04C11DB7`, reflected `0xEDB88320`)** over `{vc_id, seq_num, payload}` and stores a copy in the circular **Replay Buffer** indexed by `seq_num`.
   - At the receiver, the incoming CRC-32 is recomputed combinational/1-cycle pipelined:
     - **Match + Expected `seq_num`**: Flit is committed to the RX output queue, `rx_expected_seq` increments, and an **ACK (`ack_seq`)** frees entries from the TX Replay Buffer.
     - **CRC Mismatch (Bit Error on Silicon Bridge)**: Flit is silently dropped (never corrupts Main Die or IO Chiplet state!), `rx_nack_req` is asserted with `rx_expected_seq`, and `ucie_retry_count` increments.
     - **TX Replay**: Upon receiving `NACK(expected_seq)`, the TX FSM immediately rewinds `replay_rd_ptr = expected_seq` and retransmits all unacknowledged flits in order.
   - **Fault Injection Hook (`REG_FAULT_INJ[0]`)**: Allows software/verification to flip a bit directly on the physical UCIe TX wire for one cycle, proving deterministic end-to-end CRC detection, NACK, replay recovery, and zero payload loss.
