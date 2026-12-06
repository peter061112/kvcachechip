# 05. ISA / Command Queue, MMIO CSR Map, Error Codes & RAS/Thermal Spec

## 1. Host-to-Chip Programming Model

Host software (vLLM / SGLang / Mooncake `KVCacheOffloadConnector` via `KVChipDriver`) interacts with KVC-1000 through **PCIe Gen6 / CXL.io BAR0 MMIO CSRs** and asynchronous **Submission / Completion RingBuffers (SQ / CQ)** bridged across the IO Chiplet's **UCIe VC0/VC1** channels.

- **Zero-CPU Data Plane**: Software submits compact **128-bit Command Descriptors** describing KV block offload, restore, prefix lookup, tier migration, sparse Top-K scoring, MLA repack, or SWA eviction. All bulk data movement (Host ↔ DDR5 ↔ RDMA ↔ NVMe-oF), online quantization, ECC, and prefix indexing run autonomously in hardware.
- **CXL.mem Direct Window (Optional)**: BAR2 maps a configurable subset of uncompressed/decompressed DDR5 staging buffers for low-latency CPU/GPU direct load-store telemetry or tiny recurrent state updates (`ATTN_HYBRID_LIN`).

---

## 2. Canonical MMIO CSR Map (BAR0, 32-bit Aligned)

Exact offsets shared verbatim across `docs/05`, `rtl/kv_pkg.sv`, `verif/`, and `sw/abi.py`:

| Offset | Register Name | Access | Reset | Bitfield Description |
| --- | --- | --- | --- | --- |
| `0x000` | `REG_CHIP_ID` | RO | `0x4B561000` | ASCII `"KV"` (`0x4B56`) + Product ID `1000` |
| `0x004` | `REG_VERSION` | RO | `0x00010200` | Major `1`, Minor `2`, Patch `0` (Dual-Chiplet L2 NDP) |
| `0x008` | `REG_CTRL` | RW | `0x00000019` | `[0]=ENABLE`, `[1]=SOFT_RESET (auto-clear)`, `[2]=IRQ_EN`, `[3]=ECC_EN (def 1)`, `[4]=UCIE_RETRY_EN (def 1)`, `[5]=THERMAL_THROTTLE_EN` |
| `0x00C` | `REG_STATUS` | RO | `0x0000001D` | `[0]=READY`, `[1]=BUSY`, `[2]=SQ_EMPTY`, `[3]=CQ_EMPTY`, `[4]=UCIE_LINK_UP`, `[5]=ECC_CE_SEEN`, `[6]=ECC_UE_SEEN`, `[7]=THERMAL_WARN` |
| `0x010` | `REG_SQ_PUSH_W0` | WO | `0x00000000` | Submission Queue Descriptor Word 0 `[31:0]` |
| `0x014` | `REG_SQ_PUSH_W1` | WO | `0x00000000` | Submission Queue Descriptor Word 1 `[63:32]` |
| `0x018` | `REG_SQ_PUSH_W2` | WO | `0x00000000` | Submission Queue Descriptor Word 2 `[95:64]` |
| `0x01C` | `REG_SQ_PUSH_W3` | WO | `0x00000000` | Submission Queue Descriptor Word 3 `[127:96]` — **Write commits descriptor into SQ FIFO** |
| `0x020` | `REG_CQ_POP_W0` | RO | `0x00000000` | Completion Queue Entry Word 0 (`[15:0]=tag`, `[23:16]=status`, `[31:24]=flags`) |
| `0x024` | `REG_CQ_POP_W1` | RO | `0x00000000` | Completion Queue Entry Word 1 (`result_val`) — **Read pops entry from CQ FIFO** |
| `0x028` | `REG_SQ_CQ_DEPTH` | RO | `0x00000000` | `[15:0]=sq_count`, `[31:16]=cq_count` |
| `0x030` | `REG_FAULT_INJ` | RW | `0x00000000` | `[0]=INJ_UCIE_CRC_ERR (1-shot)`, `[1]=INJ_DDR_ECC_1BIT (1-shot)`, `[2]=INJ_DDR_ECC_2BIT (1-shot)`, `[3]=INJ_BACKPRESSURE (level)` |
| `0x034` | `REG_SWA_CFG` | RW | `0x00100004` | `[15:0]=sink_blocks (def 4)`, `[31:16]=window_blocks (def 16)` |
| `0x038` | `REG_NDP_CFG` | RW | `0x02060804` | `[7:0]=topk_k (def 4)`, `[15:8]=vec_dim (def 8)`, `[23:16]=mla_c_beats (def 6)`, `[31:24]=mla_kr_beats (def 2)` |
| `0x040` | `REG_PERF_CMDS` | RO | `0x00000000` | Total completed command descriptors |
| `0x044` | `REG_PERF_PREFIX_HITS` | RO | `0x00000000` | Radix Prefix MMU cache hit counter |
| `0x048` | `REG_PERF_PREFIX_MISSES` | RO | `0x00000000` | Radix Prefix MMU cache miss counter |
| `0x04C` | `REG_PERF_UCIE_RETRIES` | RO | `0x00000000` | UCIe D2D CRC mismatch replay count |
| `0x050` | `REG_PERF_ECC_CE` | RO | `0x00000000` | DDR5 SECDED single-bit corrected error count |
| `0x054` | `REG_PERF_ECC_UE` | RO | `0x00000000` | DDR5 SECDED double-bit uncorrectable error count |
| `0x058` | `REG_PERF_BYTES_XFER` | RO | `0x00000000` | Total compressed/raw bytes moved across tiers |
| `0x05C` | `REG_PERF_CYCLES` | RO | `0x00000000` | Free-running core clock cycle counter |
| `0x060` | `REG_IRQ_STATUS` | RW1C | `0x00000000` | `[0]=CMD_DONE`, `[1]=ECC_UE_FATAL`, `[2]=UCIE_RETRY_ALERT`, `[3]=THERMAL_TRIP` |

---

## 3. 128-Bit Command Descriptor Format (`kv_desc_t`)

```text
Word 0 [31:0]:   [7:0]=opcode | [11:8]=attn_mode | [15:12]=quant_mode | [19:16]=src_tier | [23:20]=dst_tier | [31:24]=flags
Word 1 [63:32]:  [15:0]=cmd_tag | [31:16]=length_beats (number of 128-bit KV beats or candidate blocks)
Word 2 [95:64]:  prefix_hash (32-bit Radix prefix/block lookup key)
Word 3 [127:96]: aux_addr ([15:0]=seq_pos_or_slot, [31:16]=remote_tier_addr_or_meta)
```

### Supported Opcodes

| Opcode | Name | Data Flow & Behavior | Completion `result_val` |
| --- | --- | --- | --- |
| `0x01` | `OP_KV_PUT` | Host/UCIe → Radix MMU allocate (`prefix_hash`, `attn_mode`, `seq_pos`) → Online Quantizer (`quant_mode`) → Write with SECDED ECC to `dst_tier` (`DDR5` / `RDMA` / `NVMe-oF`) | Allocated `phys_block_id` (`[15:0]`) & `was_evict` (`[16]`) |
| `0x02` | `OP_KV_GET` | Lookup `prefix_hash` in Radix MMU → Read from resident tier (`DDR5` / `RDMA` / `NVMe-oF`) with ECC check → Online Dequantizer → Stream back over UCIe to Host | Resident `phys_block_id` (`[15:0]`) & `tier_loc` (`[19:16]`) |
| `0x03` | `OP_PREFIX_LOOKUP` | Tag-only Radix CAM lookup (zero data transfer) | `[0]=hit`, `[15:1]=phys_block_id`, `[19:16]=tier_loc`, `[23:20]=quant_mode` |
| `0x04` | `OP_TIER_MIGRATE` | Autonomous zero-Host migration between `src_tier` and `dst_tier` (`DDR5 ↔ RDMA`, `DDR5 ↔ NVMe-oF`), updating MMU `tier_loc` atomically | Migrated `phys_block_id` & new `tier_loc` |
| `0x05` | `OP_NDP_TOPK_SCORE` | L2 Near-Data Sparse Block Scorer: streams `Q` beat + `length_beats` candidate `K_summary` beats, computes exact dot products, outputs Top-K winning `(block_id, score)` stream | Best (Top-1) `block_id` (`[15:0]`) & `k_selected` (`[31:16]`) |
| `0x06` | `OP_NDP_MLA_REPACK` | L2 Near-Data MLA Latent Gather/Split: reads interleaved `[c_KV | k_R]` beats from DDR5 and outputs contiguous GPU-ready SoA `[all_c_KV | all_k_R]` stream | Total repacked beats (`[15:0]`) |
| `0x07` | `OP_SWA_EVICT` | Sliding-Window + Attention Sink hardware sweep: preserves blocks with `pinned=1` (Sink tokens `< sink_blocks` & `ATTN_HYBRID_LIN` states), evicts window blocks older than `latest_pos - window_blocks` | Count of reclaimed blocks (`[15:0]`) |
| `0x08` | `OP_NOP_FENCE` | Synchronizes all in-flight DMA/UCIe/DDR writes before issuing completion | `0x00000000` |

### Descriptor Flags (`W0[31:24]`)
- `bit 0` (`FLAG_PIN_BLOCK`): Hardware-pin entry in Radix MMU (used for SWA Attention Sinks & Hybrid Linear recurrent states).
- `bit 1` (`FLAG_NO_OFFLOAD`): Bypass DDR/NVMe-oF write (telemetry/debug).
- `bit 2` (`FLAG_IRQ_ON_DONE`): Assert MSI-X / `REG_IRQ_STATUS[0]` upon completion.
- `bit 3` (`FLAG_MLA_KR_BYPASS`): Keep MLA `k_R` tail beats uncompressed (`Q_BYPASS` or `Q_FP8`) while compressing `c_KV` beats.

### Status & Error Codes (`CQ_W0[23:16]`)

| Code | Name | Meaning & Recovery Action |
| --- | --- | --- |
| `0x00` | `ST_OK` | Command completed normally (single-bit ECC corrections and UCIe retries are transparent and still return `ST_OK` while incrementing perf counters) |
| `0x01` | `ST_MISS` | `OP_PREFIX_LOOKUP` or `OP_KV_GET` missed in Radix MMU (non-fatal; inference engine falls back to GPU prefill) |
| `0x02` | `ST_INVALID_OP` | Unknown opcode or unsupported tier pair |
| `0x03` | `ST_ECC_UE` | Uncorrectable double-bit DDR5 ECC error detected during read; payload quarantined (`REG_IRQ_STATUS[1]` asserted); host invalidates KV block and recomputes prefill cleanly |
| `0x04` | `ST_UCIE_FATAL` | UCIe retry threshold exceeded (hard link failure) |
| `0x05` | `ST_TIER_FULL` | All ways in target Radix MMU set are pinned (`FLAG_PIN_BLOCK=1`) and cannot be evicted |
| `0x06` | `ST_TIMEOUT` | Remote RDMA/NVMe-oF peer timeout; host falls back to local recompute |

---

## 4. Reliability, Availability, Serviceability (RAS), Thermal & Power Delivery

### 4.1 End-to-End Data Integrity (Zero Silent Data Corruption)
1. **DDR5 Hamming (72,64) SECDED ECC (`rtl/kv_ecc_secded.sv`)**:
   - Every 64-bit DDR5 data word is protected by an 8-bit Hamming SECDED syndrome (7 Hamming parity bits + 1 overall even-parity bit).
   - **1-bit error**: Corrected inline in 1 cycle with zero latency penalty; increments `REG_PERF_ECC_CE` and sets `REG_STATUS[5]`.
   - **2-bit error**: Detected cleanly (`ded=1`), prevents silent KV corruption (which causes silent LLM hallucination!), increments `REG_PERF_ECC_UE`, sets `ST_ECC_UE` in CQ, raises `REG_IRQ_STATUS[1]`, and triggers graceful GPU fallback recomputation.
   - Full silicon augments SECDED with DDR5 On-Die ECC + x4/x8 Chipkill symbol scrubbing.
2. **UCIe 2.0 Link Protection (`rtl/kv_ucie_bridge.sv`)**:
   - IEEE 802.3 CRC-32 per flit + hardware Replay Buffer transparently corrects transient die-to-die bridge bit errors with zero software involvement.
3. **RDMA / NVMe-oF End-to-End Integrity**:
   - RoCEv2 ICRC + optional T10-DIF / CRC-32C per 4 KB KV page stored on NVMe-oF SSDs.

### 4.2 Power Delivery, Thermal Envelope & Throttling
- **Power Breakdown (205 W Typical Active / 250 W TDP)**:
  - Main Die (TSMC N4): **132 W** typ / **160 W** max (DDR5 MC+PHY 34 W, SRAM 14 W, RDMA/NVMe-oF engines 18 W, QCE 14 W, Radix MMU + L2 NDP 18 W, NoC/RV64/UCIe 34 W).
  - IO Chiplet (TSMC N6): **43 W** typ / **55 W** max (PCIe6/CXL 16 W, 2×400G PAM4 SerDes 20 W, UCIe+PLL 7 W).
  - Board/VRM + 8× DDR5 DIMM power (on-card or host-assisted DIMM rail, card VRM losses ~30 W): **30 W** typ / **35 W** max (note: 8× external DDR5 RDIMMs add ~60–72 W at system rack power, accounted explicitly in `sim/ppa_tco.py` TCO model!).
- **Thermal Throttling (`REG_CTRL[5]`)**:
  - Die junction sensors (8 distributed DTS on Main Die + 4 on IO Chiplet).
  - `Tj ≥ 92 °C`: Asserts `REG_STATUS[7]` (`THERMAL_WARN`), smoothly throttles background NVMe-oF/RDMA prefetch credits by 25% while preserving foreground GPU `OP_KV_GET` priority.
  - `Tj ≥ 102 °C`: Halves core clock via glitch-free PLL divider and raises `REG_IRQ_STATUS[3]`.
  - `Tj ≥ 110 °C`: Hardware emergency CATTRIP shutdown.
- **Power-Fail Handling**:
  - KVCache is soft state (always reconstructible from prompt tokens), so DDR5 requires **no supercapacitor battery backup** (major BOM/reliability win!). Cold NVMe-oF persistent KV indices use copy-on-write generation epochs so sudden card power loss leaves NVMe-oF pools cleanly crash-consistent on restart.
