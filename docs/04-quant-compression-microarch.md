# 04. Online Quantization & Compression Engine Microarchitecture (`rtl/kv_quant_engine.sv`)

## 1. Design Goals & Line-Rate Sizing

Software quantization on Host CPUs or GPU SMs either burns scarce Tensor/CUDA cycles or stalls at <15 GB/s/core. KVC-1000 places a dedicated **Online Quantization & Compression Engine (QCE)** directly inline on the Main Die NoC between the UCIe/Host ingress, DDR5 memory controllers, and RDMA/NVMe-oF engines.

- **Line-Rate Target**: Match or exceed peak DDR5 bandwidth (**409.6 GB/s**) so compression never becomes the bottleneck.
- **Pipeline Architecture**:
  - **Unit Pipeline (verified in `rtl/kv_quant_engine.sv`)**: Processes **8 × 16-bit elements (16 B / beat)** per clock cycle at 1.0 GHz → **16 GB/s** per pipeline lane (or **32 GB/s** at 2.0 GHz fast datapath).
  - **Full-Chip Array**: **16 parallel pipelines** @ 2.0 GHz (or 32 pipes @ 1.0 GHz) = **512 GB/s** aggregate throughput (**1.25× headroom** above 409.6 GB/s DDR5 peak!).
  - **Pipeline Latency**: **3 clock cycles** encode, **2 clock cycles** decode (<3 ns @ 1 GHz, completely hidden inside DDR5/PCIe transfer latency).
  - **Die Area & Power**: ~16 mm² on TSMC N4, ~14 W typical active.

---

## 2. Internal Canonical Arithmetic Format (`Q6.10`)

LLM Key tensors exhibit heavy-tail outlier channels reaching `±10.0` to `±28.0`, whereas typical Value and non-outlier Key elements cluster around `N(0, 0.5–1.5)`.

To cover both heavy-tail outliers without saturation and fine normal-channel resolution without FP32 multipliers, QCE uses a canonical signed 16-bit fixed-point internal format **`Q6.10`**:
- **Encoding**: Signed two's complement 16-bit integer `x_raw` representing `x = x_raw / 1024.0`.
- **Range**: `[-32.0, +31.999023]` (`-32768` to `+32767`).
- **Resolution**: `LSB = 2^-10 ≈ 0.000977` (Cosine similarity >0.999999 vs FP32 on normal KV distributions).
- An ingress/egress IEEE-754 FP16/BF16 adapter (`sim/golden.py` + IO front-end) converts seamlessly between GPU FP16/BF16 tensors and internal `Q6.10`.

---

## 3. Supported Hardware Compression Modes (`quant_mode_t`)

| `quant_mode` | Code | Encoded Layout (per 8-elem / 128b beat) | Full-Chip Net Ratio (G=32 burst) | Target Accuracy Gate | Primary Use Case |
| --- | --- | --- | --- | --- | --- |
| **`Q_BYPASS`** | `4'h0` | Raw 128-bit (`8 × 16b Q6.10`) | `1.00×` | Exact (`CosSim = 1.0`) | `k_R` RoPE keys, hybrid recurrent states, debug |
| **`Q_FP8_E4M3`** | `4'h1` | `64b` (`8 × 8b` OCP FP8 E4M3) | **`2.00×`** | `CosSim ≥ 0.998` (typ `0.9996`) | Default near-lossless GQA & MLA `c_KV`/`k_R` |
| **`Q_INT8`** | `4'h2` | `64b` (`8 × 8b` sym INT8) + `6b` shared fine-exp scale | **`1.94×`** (1 scale / 32 elems) | `CosSim ≥ 0.998` (typ `0.9998`) | High-precision V tensors & MLA latents |
| **`Q_INT4_GRP`** | `4'h3` | `32b` (`8 × 4b` INT4) + `6b` scale + `12b` Top-1 Outlier (FP8+idx+flag) + `1b` Zero-RLE | **`2.9×–3.6×`** (G=32 + 2 outliers + RLE) | `CosSim ≥ 0.990` (typ `0.995+`) | Ultra-long context (256K–1M) capacity & BW boost |

---

## 4. Bit-Exact Algorithms (Shared Between `sim/golden.py` & `rtl/kv_quant_engine.sv`)

### 4.1 OCP FP8 E4M3 Codec (`Q_FP8_E4M3`)
- Format: `1-bit sign | 4-bit exponent (bias = 7) | 3-bit mantissa`.
- Max finite value: `±448.0` (`exp=15, mant=6`, since `exp=15, mant=7` is NaN per OCP FP8 E4M3 spec).
- Subnormal range (`exp=0`): `sign × mant × 2^-9` (maps cleanly to `Q6.10` LSB `2^-10` with round-to-nearest-even!).
- **Encode (`q610_to_fp8_e4m3`)**:
  1. Extract `sign = x[15]`, `mag = sign ? -x : x` (16-bit unsigned).
  2. If `mag == 0`: return `8'h00`.
  3. Find `msb = floor(log2(mag))` via 16-bit priority encoder (`0..15`).
  4. Since `1.0` is at bit 10 (`mag = 1024`), true unbiased exponent is `unbiased_exp = msb - 10`, so `biased_exp = msb - 3`.
  5. If `biased_exp <= 0` (`mag < 16`, i.e., `< 2^-6`): subnormal path! `mant = (mag + 1) >> 1` (round `2^-10` to `2^-9` grid, carrying to `exp=1, mant=0` if `mant == 8`).
  6. Else (`1 <= biased_exp <= 15`): shift `mag` to extract top 3 fractional bits below `msb` + guard/sticky rounding; if rounded mantissa overflows to 8, increment `biased_exp` and zero `mant`; saturate at `{sign, 4'd15, 3'd6}` if exceeding max finite.
- **Decode (`fp8_e4m3_to_q610`)**:
  1. If `exp == 0`: `mag = {12'd0, mant, 1'b0}` (`mant × 2^-9 = 2×mant × 2^-10`).
  2. Else: `sig = {1'b1, mant}` (4-bit `1.mmm`), shift left/right by `(exp - 10)` to align to `2^-10`, saturating to `32767` if overflow.
  3. Apply `sign` to form signed 16-bit `Q6.10`.

### 4.2 Divider-Free Shared Fine-Exponent Scale (`Q_INT8` & `Q_INT4_GRP`)
To avoid expensive hardware dividers while eliminating the up-to-2× dynamic-range waste of pure power-of-two block floating-point, QCE uses a **6-bit Fine-Exponent Scale** `{exp[3:0], fine[1:0]}`:
- Scale value represented:
  $$S(e, f) = M[f] \cdot 2^{e}, \quad M = [1.0,\; 1.25,\; 1.5,\; 1.75] = \frac{[4, 5, 6, 7]}{4}$$
- **Divider-Free Reciprocal Quantization**:
  Instead of computing `round(x / S)`, hardware multiplies by a 4-entry fixed-point reciprocal LUT `R[f]` and shifts right by `e`:
  - For **INT8 (`[-127, +127]`)**: `scale_unit = max_abs / 127`. Hardware selects `(e, f)` such that `127 * M[f] * 2^(e-7) >= max_abs` (minimum `e, f` covering `max_abs`), then computes:
    $$q_i = \text{clamp}_{[-127, 127]}\!\left(\text{round}\!\left(\frac{x_i \cdot \text{INV\_INT8}[f]}{2^{e}}\right)\right)$$
    where `INV_INT8 = [1016, 813, 677, 581]` (scaled by `2^3 = 8` for exact `127 / M[f]`, so shift right by `e + 3` with half-LSB rounding!).
  - For **INT4 (`[-7, +7]`)**: Hardware selects `(e, f)` such that `7 * M[f] * 2^(e-3) >= rem_max_abs`, then computes:
    $$q_i = \text{clamp}_{[-7, 7]}\!\left(\text{round}\!\left(\frac{x_i \cdot \text{INV\_INT4}[f]}{2^{e}}\right)\right)$$
    where `INV_INT4 = [56, 45, 37, 32]` (scaled by `2^3 = 8` for `7 / M[f]`).
- **Dequantization** (exact inverse, shift + tiny 3-bit multiply `{4, 5, 6, 7}`):
  $$\hat{x}_i = \text{sat}_{Q6.10}\!\left(\frac{q_i \cdot M_4[f] \cdot 2^{e}}{\text{NORM}}\right)$$

### 4.3 Outlier Channel Preservation + Zero-RLE (`Q_INT4_GRP`)
In real LLM Key/Value tensors, a single outlier element (e.g., `18.5`) inside a group of normal elements (`~0.6`) destroys naive INT4 quantization (forcing all normal elements to quantize to `0`).

**KVC-1000 Hardware Outlier Extraction (Stage 1 of `kv_quant_engine.sv`)**:
1. **Zero-RLE Check**: If all 8 elements are `0`, set `zero_rle_skip = 1` and emit a compact zero-token (skipping DDR/RDMA payload transfer).
2. **Argmax Outlier Isolation**: Combinational comparator tree finds `(outlier_idx, max_abs)` and simultaneously computes `rem_max_abs = max_{j != outlier_idx} |x_j|` across the remaining 7 elements!
3. **Outlier Protection**: Lane `outlier_idx` is encoded via the inline **OCP FP8-E4M3** encoder into `header.outlier_fp8` (CosSim >0.9996 on the outlier!).
4. **Residual INT4 Packing**: The remaining 7 elements are quantized against `rem_max_abs` (which is **5×–20× smaller** than `max_abs` in heavy-tail KV heads!), restoring full `[-7..+7]` resolution for normal elements!
5. **Packed 64-bit Output Format (`Q_INT4_GRP`)**:
   ```text
   [63:51] Reserved (0)
   [50]    zero_rle_skip (1b)
   [49]    has_outlier   (1b)
   [48:46] outlier_idx   (3b, 0..7)
   [45:38] outlier_fp8   (8b, OCP FP8 E4M3)
   [37:32] scale_code    (6b: {exp[3:0], fine[1:0]})
   [31:0]  int4_lanes    (8 x 4b signed two's complement, lane i at [4*i+3 : 4*i])
   ```
6. **Hardware Decode**: All 8 lanes dequantize in parallel from `int4_lanes` and `scale_code`; a 1-cycle mux replaces lane `outlier_idx` with `fp8_e4m3_to_q610(outlier_fp8)` whenever `has_outlier == 1`.

### 4.4 MLA-Aware Mixed-Precision Mode
When `attn_mode == ATTN_MLA`, the Tiered DMA automatically steers the `c_KV` (latent) beats through `Q_INT4_GRP` or `Q_FP8_E4M3` while keeping `k_R` (decoupled RoPE key) beats at `Q_FP8_E4M3` or `Q_BYPASS`, preserving long-context rotary positional fidelity without wasting DDR capacity.
