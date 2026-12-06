# 03. Multi-Attention PagedKV Memory Layout, Radix MMU & L2 Near-Data Engine Spec

## 1. Universal Multi-Attention Hardware Abstraction

A defining requirement of **KVC-1000** is native hardware support across all major production attention mechanisms—without forcing model-specific chip respins or inflating memory footprint on compressed attention variants.

KVC-1000 unifies all attention families under a **5-Mode Hardware Attention Descriptor (`attn_mode_t`)** interpreted natively by the **PagedKV MMU**, **Online Quantizer**, and **L2 Near-Data Engine**:

| `attn_mode` | Code | Target Models | Native On-DDR Block Layout | Hardware Policy & L2 NDP Behavior |
| --- | --- | --- | --- | --- |
| **`ATTN_GQA`** | `4'h0` | Qwen3-72B/235B, Llama-3/4, MHA/MQA | Paged `[K_block | V_block]` per layer & KV-head group; `block_tokens = 16/32/64` | Radix prefix dedup across sessions; per-group quant (K per-channel/group, V per-token/group); LRU eviction |
| **`ATTN_MLA`** | `4'h1` | DeepSeek-V2 / V3 / R1 | **Latent-Native** `[c_KV (d_c=512) | k_R (d_R=64)]` packed per token, **NEVER expanded** to `n_heads × d_head` in DDR! | **14×–18× smaller** than naive expanded MHA; protects `k_R` (RoPE key, sensitive to low-bit quant) at higher precision (FP8/FP16) while compressing `c_KV` to FP8/INT4; L2 NDP performs zero-copy `c_KV`/`k_R` split-gather & de-interleave on egress |
| **`ATTN_SWA_SINK`** | `4'h2` | Mistral, Gemma, StreamingLLM | Two logical segments per sequence: **Pinned Sink Prefix** (`[0 .. sink_tokens-1]`) + **Ring Sliding Window** (`window_blocks`) | Hardware `OP_SWA_EVICT` automatically wraps and reclaims oldest non-sink window pages while hardware-pinning Sink blocks (`PIN_BIT=1`) against LRU eviction |
| **`ATTN_HYBRID_LIN`** | `4'h3` | Qwen3.5, Jamba, MiniMax-01, Mamba-Attention | Dual-type page table: **Type-A Fixed Recurrent State** (`S` matrix per linear layer, fixed bytes independent of ctx) + **Type-B Standard Paged KV** (for full-attention layers) | Hardware tags linear-state checkpoints with `STATE_PIN=1` + version epoch; supports fast O(1) multi-turn Agent branch rollback by snapshotting fixed linear state alongside shared full-attention KV prefix blocks |
| **`ATTN_SPARSE`** | `4'h4` | NSA (Native Sparse Attn), Quest, DeepSeek Sparse Attention | Each KV page stores payload + compact **Block Summary Descriptor** (`K_centroid` / `[K_min, K_max]`, 1/16th–1/64th size of full page) in contiguous Summary Bank | On decode, GPU sends Query vector `Q`; **L2 NDP Top-K Scorer** scans all Block Summaries locally at 328 GB/s DDR5 speed, selects Top-K blocks, and DMAs **only Top-K blocks** back to GPU (**8×–16× PCIe/RDMA bandwidth amplification!**) |

---

## 2. Memory Footprint Math (Anchored Models)

### Model A: DeepSeek-V3 (671B MoE, MLA, 61 Layers)
- `d_c = 512` (compressed KV latent), `d_R = 64` (decoupled RoPE key) → **576 elements/token/layer**.
- **FP16/BF16 native MLA**: `61 × 576 × 2 B = 70,272 B/token` (~68.6 KiB/token).
  - At **128K context**: **8.58 GiB / session**.
  - At **1M context**: **68.6 GiB / session**.
- **KVC-1000 Online Hybrid Quant (`c_KV` INT4+Outlier, `k_R` FP8)**:
  - `c_KV`: `512 × 0.56 B` (~288 B incl. scales/outliers) + `k_R`: `64 × 1 B` (64 B) = **352 B/token/layer** → **21,472 B/token** (~**21.0 KiB/token**, **3.27×** compression over BF16 MLA!).
  - At **128K context**: **2.62 GiB / session** → A single 1 TB DDR5 KVC-1000 card holds **~370 concurrent 128K DeepSeek-V3 sessions** (vs ~35 sessions on an 8×H200 node's leftover HBM!).

### Model B: Qwen3-72B (Dense GQA, 80 Layers, 8 KV Heads, `d_head = 128`)
- `80 × 8 × 128 × 2(K/V) = 163,840 elements/token`.
- **BF16 GQA**: `327,680 B/token` (**320 KiB/token**).
  - At **128K context**: **40.0 GiB / session** (barely 1–2 sessions fit in a single H200 after weights!).
  - At **1M context**: **320 GiB / session** (exceeds a single GPU's entire HBM!).
- **KVC-1000 Online Quant**:
  - **FP8-E4M3**: `160 KiB/token` (**20.0 GiB @ 128K**).
  - **INT4 + Outlier Protection**: `~91 KiB/token` (**3.5× net**, **11.4 GiB @ 128K**, **91 GiB @ 1M**).
  - A single 1 TB DDR5 KVC-1000 card holds **~85 concurrent 128K Qwen3-72B sessions** or **~10 concurrent 1M sessions**!

### Model C: Qwen3-235B-A22B (MoE GQA, 94 Layers, 4 KV Heads, `d_head = 128`)
- `94 × 4 × 128 × 2(K/V) = 96,256 elements/token`.
- **BF16 GQA**: `192,512 B/token` (**188 KiB/token** → **23.5 GiB @ 128K**, **188 GiB @ 1M**).
- **KVC-1000 INT4 + Outlier**: `~54 KiB/token` (**6.7 GiB @ 128K**, **54 GiB @ 1M**).

### Model D: Hybrid Linear + Full Attention (64 Layers: 48 Linear + 16 Full GQA, 4 KV Heads, `d_head = 256`)
- **Full-attention KV**: `16 × 4 × 256 × 2 × 2 B = 64 KiB/token` (**8.0 GiB @ 128K**).
- **Linear-attention recurrent state**: Fixed **<2 MiB/session** independent of context length!
- KVC-1000 pins the 2 MiB recurrent state in On-Die SRAM/DDR5 (`ATTN_HYBRID_LIN`) while tiering and compressing the 16 full-attention KV layers identically to GQA.

---

## 3. Multi-Attention PagedKV MMU & Radix Prefix Matcher (`rtl/kv_radix_mmu.sv`)

### Architecture
- **Prefix Keying**: Each KV block (e.g., 16 or 32 tokens) is addressed by a rolling **Prefix Hash** `H(parent_hash, token_ids[0..B-1], layer_group, attn_mode)` (64-bit architectural, 32-bit scaled hash key in RTL synthesis target).
- **Directory Structure**:
  - **On-Die Tag CAM / Set-Associative Directory**: 4-way set-associative in RTL (`NUM_SETS × 4 ways`, scaled in full silicon to 16 MB SRAM holding 1M+ hot entries + DDR5 overflow table).
  - Each Directory Entry stores:
    - `valid` (1b), `pinned` (1b — used for SWA Sink blocks & Hybrid Linear states), `dirty` (1b)
    - `tag_key` (32b/64b prefix hash)
    - `phys_block_id` (16b/24b physical address pointer)
    - `tier_loc` (3b: `TIER_SRAM`, `TIER_DDR5`, `TIER_RDMA`, `TIER_NVMEOF`)
    - `attn_mode` (4b), `quant_mode` (4b)
    - `lru_age` / `swa_seq_pos` (16b sequence position for deterministic SWA window eviction)
- **Lookup Latency**: **2 cycles** (1 cycle hash-index SRAM read + 1 cycle parallel 4-way tag compare + LRU/hit update) → **500M lookups/sec** per bank!
- **Eviction Policy**:
  - **Normal (`ATTN_GQA` / `ATTN_MLA` / `ATTN_SPARSE`)**: Pseudo-LRU selecting oldest unpinned way; if `dirty`, triggers autonomous write-back demotion (`DDR5 → RDMA/NVMe-oF`) before slot reuse.
  - **SWA + Sink (`ATTN_SWA_SINK`)**: `OP_SWA_EVICT` scans entries matching session/mode: any entry with `swa_seq_pos < sink_tokens` is protected (`pinned=1`); entries outside `[latest_pos - window_blocks, latest_pos]` are invalidated in bulk, immediately reclaiming DDR capacity without touching Sink tokens.
  - **Hybrid (`ATTN_HYBRID_LIN`)**: Recurrent state pages carry `pinned=1` until explicit session release, preventing catastrophic loss of non-recomputable linear recurrent state during KV pressure.

---

## 4. L2 Near-Data Lightweight Attention-Support Engine (`rtl/kv_ndp_engine.sv`)

Rather than spending 150+ mm² and 150 W on a full FP16/BF16 FlashAttention compute array (L3), KVC-1000 puts **14 mm² (~12 W)** into two surgical L2 Near-Data primitives that eliminate 80–95% of unnecessary PCIe/RDMA traffic:

### 4.1 Hardware Top-K Sparse Block Scorer (`OP_NDP_TOPK_SCORE`)
Used by **NSA, Quest, and DeepSeek Sparse Attention**:
1. When KV blocks are written via `OP_KV_PUT (ATTN_SPARSE)`, the engine maintains a compact 8-element / 16-element quantized **Block Summary Vector** `K_sum[b]` (mean/centroid or max-abs envelope of keys in block `b`) inside the fast on-die/DDR5 Summary Bank.
2. On a decode step, the GPU sends a compact Query vector `Q` (just a few hundred bytes!) with `OP_NDP_TOPK_SCORE(topk_k=K, num_blocks=N)`.
3. The hardware vector dot-product pipeline streams `K_sum[0..N-1]` at DDR5 line rate (`score[b] = sum_i Q[i] * K_sum[b][i]`, exact signed 32-bit accumulator) into a **streaming hardware Top-K Min-Heap / Insertion Sorter** with deterministic tie-breaking (higher score wins; ties broken by lower `block_id`).
4. Only the **Top-K winning `block_id`s** (and optionally their dequantized KV payloads via chained DMA) are shipped back over PCIe6/RDMA!
   - **Bandwidth Amplification**: At 256K context (4,096 blocks of 64 tokens) with `Top-K = 256` (6.25% sparsity), PCIe egress drops **16×**, keeping decode TPOT under 12 ms even from DDR5!

### 4.2 MLA Latent Gather & Split/Repack Unit (`OP_NDP_MLA_REPACK`)
Used by **DeepSeek-V2/V3/R1 MLA**:
1. KVC-1000 stores MLA tokens natively as contiguous packed blocks of `[c_KV (d_c) | k_R (d_R)]`, with independent precision control (`c_KV` quantized to FP8/INT4 while `k_R` stays FP8/INT8/FP16 to preserve RoPE phase accuracy).
2. On `OP_NDP_MLA_REPACK`, the hardware reads scattered physical pages belonging to a session's prefix + suffix, de-interleaves the latent `c_KV` stream and decoupled RoPE `k_R` stream into GPU-friendly contiguous SoA (Structure-of-Arrays) tensors `[all_c_KV | all_k_R]`, optionally applying a hardware lane-scale/repack step so the GPU's `flash_mla_with_kvcache` kernel consumes the buffer directly with zero host/GPU transpose kernel overhead!

---

## 5. Four-Tier Autonomous Memory & Storage Hierarchy

| Tier | Medium | Typical Capacity / Node | Bandwidth | Access Latency | Managed By |
| --- | --- | --- | --- | --- | --- |
| **Tier 0** | GPU HBM3E (8×H200/B200) | 1.1–1.5 TB (0.4–0.6 TB KV) | 38–64 TB/s agg | <0.2 μs | Inference Engine (vLLM/SGLang) |
| **Tier 1** | KVC-1000 On-Die SRAM | 64 MB / card | 2.0 TB/s | ~15 ns | Hardware Radix MMU & Prefetcher |
| **Tier 2** | KVC-1000 Local DDR5-6400 | 1–2 TB raw (**3.5–7 TB eff.**) | **409.6 GB/s** (~328 eff) | ~0.07 μs (+2 μs PCIe6) | Hardware Tiered DMA + QCE |
| **Tier 3** | Cluster RDMA KV Pool (800G RoCEv2) | 16–64 TB / rack | **100 GB/s** uni / card | ~2.5–6 μs | Hardware RDMA NIC Engine (zero CPU) |
| **Tier 4** | Remote NVMe-oF SSD JBOF | 100 TB–1 PB / rack | **60–80 GB/s** / card | ~45–90 μs | Hardware NVMe-oF Engine (zero CPU) |
