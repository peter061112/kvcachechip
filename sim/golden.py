"""Bit-exact hardware golden reference models for KVC-1000.

Every arithmetic function in this module is bit-for-bit identical to the
synthesizable SystemVerilog RTL under ``rtl/``:
  - Q6.10 <-> OCP FP8-E4M3 (kv_quant_engine.sv)
  - Divider-free Fine-Exponent INT8 & INT4 + Outlier Preservation + Zero-RLE (kv_quant_engine.sv)
  - Hamming (72,64) SECDED ECC codec (kv_ecc_secded.sv)
  - IEEE 802.3 CRC-32 over UCIe 96-bit flit header+payload (kv_ucie_bridge.sv)
  - L2 Near-Data Top-K Sparse Block Scorer & MLA split/repack (kv_ndp_engine.sv)
  - 4-Way Set-Associative Multi-Attention Radix Prefix MMU (kv_radix_mmu.sv)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

# ---------------------------------------------------------------------------
# Canonical Enumerations (must match rtl/kv_pkg.sv and sw/abi.py)
# ---------------------------------------------------------------------------
ATTN_GQA = 0
ATTN_MLA = 1
ATTN_SWA_SINK = 2
ATTN_HYBRID_LIN = 3
ATTN_SPARSE = 4

Q_BYPASS = 0
Q_FP8_E4M3 = 1
Q_INT8 = 2
Q_INT4_GRP = 3

TIER_HOST = 0
TIER_SRAM = 1
TIER_DDR5 = 2
TIER_RDMA = 3
TIER_NVMEOF = 4

# Fine-exponent scale constants shared verbatim with kv_quant_engine.sv
M4_LUT = (4, 5, 6, 7)
INV_M4_LUT = (1024, 819, 683, 585)  # round(4 * 1024 / M4[f])


# ---------------------------------------------------------------------------
# Q6.10 Fixed-Point Conversion Helpers
# ---------------------------------------------------------------------------
def clamp_i16(v: int) -> int:
    if v > 32767:
        return 32767
    if v < -32768:
        return -32768
    return int(v)


def float_to_q610(val: float) -> int:
    """Convert float to signed 16-bit Q6.10 (1.0 = 1024, range [-32.0, +31.999])."""
    return clamp_i16(int(np.rint(val * 1024.0)))


def q610_to_float(x: int) -> float:
    return float(x) / 1024.0


def array_float_to_q610(arr: np.ndarray) -> np.ndarray:
    scaled = np.rint(np.asarray(arr, dtype=np.float64) * 1024.0)
    return np.clip(scaled, -32768, 32767).astype(np.int16)


def array_q610_to_float(arr: np.ndarray) -> np.ndarray:
    return np.asarray(arr, dtype=np.float64) / 1024.0


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    va = np.asarray(a, dtype=np.float64).ravel()
    vb = np.asarray(b, dtype=np.float64).ravel()
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


# ---------------------------------------------------------------------------
# OCP FP8-E4M3 <-> Q6.10 Bit-Exact Codec
# ---------------------------------------------------------------------------
def _abs_q610_sat15(x: int) -> Tuple[int, int]:
    """Return (sign_bit, mag_15bit) where -32768 saturates mag to 32767."""
    x = clamp_i16(int(x))
    if x < 0:
        mag = -x
        if mag > 32767:
            mag = 32767
        return 1, mag
    return 0, x


def q610_to_fp8_e4m3(x: int) -> int:
    """Bit-exact Q6.10 signed 16-bit -> OCP FP8-E4M3 (uint8)."""
    sign, mag = _abs_q610_sat15(x)
    if mag == 0:
        return 0

    msb = mag.bit_length() - 1  # 0..14
    if msb <= 3:
        # Subnormal path: mag in 1..15 -> round(mag / 2)
        m_round = (mag + 1) >> 1  # 1..8
        if m_round == 8:
            exp = 1
            mant = 0
        else:
            exp = 0
            mant = m_round
    else:
        exp_raw = msb - 3  # 1..11
        mant_raw = (mag >> (msb - 3)) & 0x7
        round_bit = (mag >> (msb - 4)) & 0x1
        mant_sum = mant_raw + round_bit
        if mant_sum == 8:
            exp = exp_raw + 1
            mant = 0
        else:
            exp = exp_raw
            mant = mant_sum
    return ((sign & 1) << 7) | ((exp & 0xF) << 3) | (mant & 0x7)


def fp8_e4m3_to_q610(fp8: int) -> int:
    """Bit-exact OCP FP8-E4M3 (uint8) -> Q6.10 signed 16-bit."""
    fp8 = int(fp8) & 0xFF
    sign = (fp8 >> 7) & 1
    exp = (fp8 >> 3) & 0xF
    mant = fp8 & 0x7

    if exp == 0:
        mag = mant << 1
    elif exp == 15 and mant == 7:
        return 0  # OCP E4M3 NaN -> 0
    else:
        sig = 8 + mant
        mag = sig << exp

    if sign:
        if mag >= 32768:
            return -32768
        return -mag
    if mag > 32767:
        return 32767
    return mag


# ---------------------------------------------------------------------------
# Divider-Free Fine-Exponent Scale Selection & Quantize/Dequantize
# ---------------------------------------------------------------------------
def select_fine_exp_scale(max_abs: int, qmax: int) -> int:
    """Return 6-bit scale_code = (exp << 2) | fine with smallest coverage >= max_abs."""
    max_abs = int(max_abs)
    for exp in range(13):  # 0..12
        for fine in range(4):  # 0..3
            ceil_val = ((qmax * M4_LUT[fine]) << exp) >> 2
            if ceil_val >= max_abs:
                return (exp << 2) | fine
    return (12 << 2) | 3


def quant_scalar_fine(x: int, scale_code: int, qmax: int) -> int:
    """Quantize a single Q6.10 element using 6-bit fine-exponent scale."""
    sign, mag = _abs_q610_sat15(x)
    exp = (scale_code >> 2) & 0xF
    fine = scale_code & 0x3
    prod = mag * INV_M4_LUT[fine]
    q_mag = (prod + (1 << (exp + 9))) >> (exp + 10)
    if q_mag > qmax:
        q_mag = qmax
    return -q_mag if (sign and q_mag != 0) else q_mag


def dequant_scalar_fine(q: int, scale_code: int) -> int:
    """Dequantize a single signed integer q using 6-bit fine-exponent scale."""
    exp = (scale_code >> 2) & 0xF
    fine = scale_code & 0x3
    sign = 1 if q < 0 else 0
    q_mag = -q if q < 0 else q
    mag = ((q_mag * M4_LUT[fine]) << exp) >> 2
    if sign:
        return -32768 if mag >= 32768 else -mag
    return 32767 if mag > 32767 else mag


# ---------------------------------------------------------------------------
# Beat-Level (8 x 16-bit Q6.10 = 128-bit) Quantization & Compression Engine
# Matches rtl/kv_quant_engine.sv bit-for-bit!
# ---------------------------------------------------------------------------
def pack_lanes_128(lanes: Sequence[int]) -> int:
    assert len(lanes) == 8
    word = 0
    for i, v in enumerate(lanes):
        word |= (int(v) & 0xFFFF) << (16 * i)
    return word


def unpack_lanes_128(word: int) -> List[int]:
    out: List[int] = []
    for i in range(8):
        u16 = (word >> (16 * i)) & 0xFFFF
        out.append(u16 - 65536 if u16 >= 32768 else u16)
    return out


def quant_beat_encode(lanes: Sequence[int], quant_mode: int) -> Tuple[int, int]:
    """Encode 8 Q6.10 lanes into (payload_lo_64, payload_hi_64).

    Layouts match docs/04 and rtl/kv_quant_engine.sv:
      - Q_BYPASS   : 128-bit raw Q6.10 across (lo, hi)
      - Q_FP8_E4M3 : lo = 8x8b FP8-E4M3, hi = 0
      - Q_INT8     : lo = 8x8b signed INT8, hi[5:0] = scale_code, hi[6] = zero_rle
      - Q_INT4_GRP : lo[31:0]  = 8x4b signed INT4,
                     lo[37:32] = scale_code (6b),
                     lo[45:38] = outlier_fp8 (8b),
                     lo[48:46] = outlier_idx (3b),
                     lo[49]    = has_outlier (1b),
                     lo[50]    = zero_rle_skip (1b),
                     hi        = 0
    """
    assert len(lanes) == 8
    lanes_i16 = [clamp_i16(int(v)) for v in lanes]
    mags = [_abs_q610_sat15(v)[1] for v in lanes_i16]
    all_zero = all(m == 0 for m in mags)

    if quant_mode == Q_BYPASS:
        w128 = pack_lanes_128(lanes_i16)
        return (w128 & ((1 << 64) - 1)), ((w128 >> 64) & ((1 << 64) - 1))

    if quant_mode == Q_FP8_E4M3:
        lo = 0
        for i in range(8):
            lo |= (q610_to_fp8_e4m3(lanes_i16[i]) & 0xFF) << (8 * i)
        return lo, 0

    if quant_mode == Q_INT8:
        if all_zero:
            return 0, (1 << 6)  # zero_rle flag
        max_abs = max(mags)
        scale_code = select_fine_exp_scale(max_abs, 127)
        lo = 0
        for i in range(8):
            q = quant_scalar_fine(lanes_i16[i], scale_code, 127)
            lo |= (q & 0xFF) << (8 * i)
        return lo, scale_code & 0x3F

    if quant_mode == Q_INT4_GRP:
        if all_zero:
            return (1 << 50), 0
        # Argmax outlier isolation (lowest index wins ties, matching RTL)
        outlier_idx = 0
        max_abs = mags[0]
        for i in range(1, 8):
            if mags[i] > max_abs:
                max_abs = mags[i]
                outlier_idx = i
        outlier_fp8 = q610_to_fp8_e4m3(lanes_i16[outlier_idx])
        rem_max_abs = max((mags[i] for i in range(8) if i != outlier_idx), default=0)
        scale_code = select_fine_exp_scale(rem_max_abs, 7)

        int4_pack = 0
        for i in range(8):
            if i == outlier_idx:
                q = 0
            else:
                q = quant_scalar_fine(lanes_i16[i], scale_code, 7)
            int4_pack |= (q & 0xF) << (4 * i)

        lo = (
            (int4_pack & 0xFFFFFFFF)
            | ((scale_code & 0x3F) << 32)
            | ((outlier_fp8 & 0xFF) << 38)
            | ((outlier_idx & 0x7) << 46)
            | (1 << 49)  # has_outlier = 1
        )
        return lo, 0

    raise ValueError(f"Unsupported quant_mode: {quant_mode}")


def quant_beat_decode(lo: int, hi: int, quant_mode: int) -> List[int]:
    """Decode (payload_lo_64, payload_hi_64) back into 8 signed Q6.10 lanes."""
    lo &= (1 << 64) - 1
    hi &= (1 << 64) - 1

    if quant_mode == Q_BYPASS:
        return unpack_lanes_128(lo | (hi << 64))

    if quant_mode == Q_FP8_E4M3:
        return [fp8_e4m3_to_q610((lo >> (8 * i)) & 0xFF) for i in range(8)]

    if quant_mode == Q_INT8:
        if (hi >> 6) & 1:
            return [0] * 8
        scale_code = hi & 0x3F
        out: List[int] = []
        for i in range(8):
            u8 = (lo >> (8 * i)) & 0xFF
            q = u8 - 256 if u8 >= 128 else u8
            out.append(dequant_scalar_fine(q, scale_code))
        return out

    if quant_mode == Q_INT4_GRP:
        if (lo >> 50) & 1:
            return [0] * 8
        scale_code = (lo >> 32) & 0x3F
        outlier_fp8 = (lo >> 38) & 0xFF
        outlier_idx = (lo >> 46) & 0x7
        has_outlier = (lo >> 49) & 1
        out = []
        for i in range(8):
            u4 = (lo >> (4 * i)) & 0xF
            q = u4 - 16 if u4 >= 8 else u4
            val = dequant_scalar_fine(q, scale_code)
            if has_outlier and i == outlier_idx:
                val = fp8_e4m3_to_q610(outlier_fp8)
            out.append(val)
        return out

    raise ValueError(f"Unsupported quant_mode: {quant_mode}")


def quant_tensor_roundtrip(tensor: np.ndarray, quant_mode: int) -> np.ndarray:
    """Roundtrip an arbitrary float tensor (multiple of 8) through QCE golden model."""
    flat = np.asarray(tensor, dtype=np.float64).ravel()
    pad = (-len(flat)) % 8
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.float64)])
    q610 = array_float_to_q610(flat)
    out = np.empty_like(q610)
    for i in range(0, len(q610), 8):
        lo, hi = quant_beat_encode(q610[i : i + 8].tolist(), quant_mode)
        out[i : i + 8] = quant_beat_decode(lo, hi, quant_mode)
    res = array_q610_to_float(out)
    return res[: len(res) - pad] if pad else res


# ---------------------------------------------------------------------------
# Hamming (72,64) SECDED ECC Codec (matches rtl/kv_ecc_secded.sv)
# ---------------------------------------------------------------------------
# Classic systematic SECDED: positions 1..71 carry 7 Hamming parity bits at
# powers of two {1,2,4,8,16,32,64} and 64 data bits at the remaining positions
# {3,5,6,7,9..15,17..31,33..63,65..71}; bit 71 (index 71, 0-based) is overall
# even parity over bits 0..70.
_DATA_POSITIONS: Tuple[int, ...] = tuple(
    pos for pos in range(1, 72) if (pos & (pos - 1)) != 0
)
assert len(_DATA_POSITIONS) == 64

_PARITY_MASKS: Tuple[int, ...] = tuple(
    sum(1 << d_idx for d_idx, pos in enumerate(_DATA_POSITIONS) if (pos & (1 << p_bit)))
    for p_bit in range(7)
)


def _popcount_parity(v: int) -> int:
    return bin(v).count("1") & 1


def ecc_secded_encode(data64: int) -> int:
    """Encode 64-bit data into 72-bit codeword {overall_p[71], hamming_p[70:64], data[63:0]}."""
    data64 &= (1 << 64) - 1
    p_bits = 0
    for p_idx in range(7):
        if _popcount_parity(data64 & _PARITY_MASKS[p_idx]):
            p_bits |= 1 << p_idx
    overall = _popcount_parity(data64) ^ _popcount_parity(p_bits)
    return data64 | (p_bits << 64) | (overall << 71)


def ecc_secded_decode(code72: int) -> Tuple[int, bool, bool]:
    """Decode 72-bit codeword -> (corrected_data64, ce_single_bit, ue_double_bit)."""
    code72 &= (1 << 72) - 1
    data64 = code72 & ((1 << 64) - 1)
    p_rx = (code72 >> 64) & 0x7F
    overall_rx = (code72 >> 71) & 1

    syndrome = 0
    for p_idx in range(7):
        calc = _popcount_parity(data64 & _PARITY_MASKS[p_idx]) ^ ((p_rx >> p_idx) & 1)
        if calc:
            syndrome |= 1 << p_idx

    overall_err = _popcount_parity(data64) ^ _popcount_parity(p_rx) ^ overall_rx

    if syndrome == 0 and overall_err == 0:
        return data64, False, False
    if overall_err == 1:
        # Single-bit error (either in data, hamming parity, or overall parity bit)
        if syndrome != 0 and syndrome <= 71 and (syndrome & (syndrome - 1)) != 0:
            # Flip corresponding data bit
            d_idx = _DATA_POSITIONS.index(syndrome)
            data64 ^= 1 << d_idx
        return data64, True, False
    # syndrome != 0 and overall_err == 0 -> Double-bit uncorrectable error!
    return data64, False, True


# ---------------------------------------------------------------------------
# IEEE 802.3 CRC-32 (reflected polynomial 0xEDB88320, matches kv_ucie_bridge.sv)
# ---------------------------------------------------------------------------
def crc32_ieee_96bit(word96: int) -> int:
    """Bit-exact IEEE 802.3 CRC-32 over 96-bit word (12 bytes LSB-first)."""
    crc = 0xFFFFFFFF
    for byte_idx in range(12):
        b = (word96 >> (8 * byte_idx)) & 0xFF
        crc ^= b
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ 0xEDB88320
            else:
                crc >>= 1
    return (crc ^ 0xFFFFFFFF) & 0xFFFFFFFF


# ---------------------------------------------------------------------------
# L2 Near-Data Engine Golden Models (matches rtl/kv_ndp_engine.sv)
# ---------------------------------------------------------------------------
def ndp_topk_score(
    q_lanes: Sequence[int],
    k_summary_beats: Sequence[Sequence[int]],
    topk_k: int,
) -> List[Tuple[int, int]]:
    """Compute exact 32-bit signed dot product Q . K_sum[b] and return Top-K (block_id, score).

    Deterministic tie-breaking: higher score wins; equal scores prefer lower block_id.
    """
    assert len(q_lanes) == 8
    q = [clamp_i16(int(v)) for v in q_lanes]
    scored: List[Tuple[int, int]] = []
    for blk_id, k_lanes in enumerate(k_summary_beats):
        assert len(k_lanes) == 8
        acc = 0
        for i in range(8):
            acc += q[i] * clamp_i16(int(k_lanes[i]))
        # Saturate / mask to signed 32-bit matching RTL accumulator
        acc = max(-(1 << 31), min((1 << 31) - 1, acc))
        scored.append((blk_id, acc))
    scored.sort(key=lambda item: (-item[1], item[0]))
    k = max(1, min(int(topk_k), len(scored)))
    return scored[:k]


def ndp_mla_repack(
    interleaved_beats: Sequence[int],
    c_beats_per_tok: int,
    kr_beats_per_tok: int,
) -> Tuple[List[int], List[int]]:
    """Split interleaved MLA beats [c_KV_t0, k_R_t0, c_KV_t1, k_R_t1, ...] into SoA (all_c_KV, all_k_R)."""
    stride = c_beats_per_tok + kr_beats_per_tok
    assert stride > 0 and len(interleaved_beats) % stride == 0
    c_out: List[int] = []
    kr_out: List[int] = []
    for base in range(0, len(interleaved_beats), stride):
        c_out.extend(interleaved_beats[base : base + c_beats_per_tok])
        kr_out.extend(interleaved_beats[base + c_beats_per_tok : base + stride])
    return c_out, kr_out


# ---------------------------------------------------------------------------
# Multi-Attention 4-Way Set-Associative Radix Prefix MMU Golden Model
# Matches rtl/kv_radix_mmu.sv!
# ---------------------------------------------------------------------------
@dataclass
class RadixEntry:
    valid: bool = False
    pinned: bool = False
    tag_key: int = 0
    phys_block_id: int = 0
    tier_loc: int = TIER_DDR5
    attn_mode: int = ATTN_GQA
    quant_mode: int = Q_BYPASS
    seq_pos: int = 0
    lru_stamp: int = 0


@dataclass
class RadixMMUModel:
    num_sets: int = 16
    num_ways: int = 4
    sets: List[List[RadixEntry]] = field(default_factory=list)
    stamp_counter: int = 0
    hits: int = 0
    misses: int = 0

    def __post_init__(self) -> None:
        if not self.sets:
            self.sets = [
                [RadixEntry(phys_block_id=s * self.num_ways + w) for w in range(self.num_ways)]
                for s in range(self.num_sets)
            ]

    def _set_idx(self, key: int) -> int:
        return int(key) & (self.num_sets - 1)

    def lookup(self, key: int) -> Optional[RadixEntry]:
        key &= 0xFFFFFFFF
        s = self._set_idx(key)
        for entry in self.sets[s]:
            if entry.valid and entry.tag_key == key:
                self.stamp_counter += 1
                entry.lru_stamp = self.stamp_counter
                self.hits += 1
                return entry
        self.misses += 1
        return None

    def allocate_or_update(
        self,
        key: int,
        attn_mode: int,
        quant_mode: int,
        tier_loc: int,
        seq_pos: int,
        pinned: bool,
    ) -> Tuple[Optional[RadixEntry], bool]:
        """Return (entry, was_eviction). Returns (None, False) if all ways pinned."""
        key &= 0xFFFFFFFF
        s = self._set_idx(key)
        ways = self.sets[s]
        # 1. Existing tag hit -> update in place
        for entry in ways:
            if entry.valid and entry.tag_key == key:
                self.stamp_counter += 1
                entry.attn_mode = attn_mode
                entry.quant_mode = quant_mode
                entry.tier_loc = tier_loc
                entry.seq_pos = seq_pos
                entry.pinned = pinned or (attn_mode == ATTN_HYBRID_LIN)
                entry.lru_stamp = self.stamp_counter
                return entry, False
        # 2. Free invalid way
        for entry in ways:
            if not entry.valid:
                self.stamp_counter += 1
                entry.valid = True
                entry.tag_key = key
                entry.attn_mode = attn_mode
                entry.quant_mode = quant_mode
                entry.tier_loc = tier_loc
                entry.seq_pos = seq_pos
                entry.pinned = pinned or (attn_mode == ATTN_HYBRID_LIN)
                entry.lru_stamp = self.stamp_counter
                return entry, False
        # 3. Evict oldest unpinned way (LRU)
        candidates = [e for e in ways if not e.pinned]
        if not candidates:
            return None, False
        victim = min(candidates, key=lambda e: e.lru_stamp)
        self.stamp_counter += 1
        victim.valid = True
        victim.tag_key = key
        victim.attn_mode = attn_mode
        victim.quant_mode = quant_mode
        victim.tier_loc = tier_loc
        victim.seq_pos = seq_pos
        victim.pinned = pinned or (attn_mode == ATTN_HYBRID_LIN)
        victim.lru_stamp = self.stamp_counter
        return victim, True

    def swa_evict(self, latest_pos: int, sink_blocks: int, window_blocks: int) -> int:
        """Evict ATTN_SWA_SINK entries older than latest_pos - window_blocks while preserving sinks & pinned."""
        cutoff = max(0, latest_pos - window_blocks)
        reclaimed = 0
        for ways in self.sets:
            for entry in ways:
                if (
                    entry.valid
                    and entry.attn_mode == ATTN_SWA_SINK
                    and not entry.pinned
                    and entry.seq_pos >= sink_blocks
                    and entry.seq_pos < cutoff
                ):
                    entry.valid = False
                    reclaimed += 1
        return reclaimed
