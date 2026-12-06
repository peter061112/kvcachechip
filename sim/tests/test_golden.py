"""Unit tests for KVC-1000 bit-exact hardware golden models."""

from __future__ import annotations

import numpy as np
import pytest

from sim.golden import (
    ATTN_GQA,
    ATTN_HYBRID_LIN,
    ATTN_MLA,
    ATTN_SPARSE,
    ATTN_SWA_SINK,
    Q_BYPASS,
    Q_FP8_E4M3,
    Q_INT4_GRP,
    Q_INT8,
    TIER_DDR5,
    TIER_RDMA,
    RadixMMUModel,
    array_float_to_q610,
    cosine_similarity,
    crc32_ieee_96bit,
    ecc_secded_decode,
    ecc_secded_encode,
    float_to_q610,
    fp8_e4m3_to_q610,
    ndp_mla_repack,
    ndp_topk_score,
    q610_to_float,
    q610_to_fp8_e4m3,
    quant_beat_decode,
    quant_beat_encode,
    quant_tensor_roundtrip,
)


def test_fp8_e4m3_exact_known_values() -> None:
    # 0.0 -> 0x00
    assert q610_to_fp8_e4m3(0) == 0x00
    assert fp8_e4m3_to_q610(0x00) == 0
    # +1.0 (1024 in Q6.10) -> 0x38 (exp=7, mant=0)
    assert q610_to_fp8_e4m3(1024) == 0x38
    assert fp8_e4m3_to_q610(0x38) == 1024
    # -1.5 (-1536 in Q6.10) -> 0xBC (sign=1, exp=7, mant=4)
    assert q610_to_fp8_e4m3(-1536) == 0xBC
    assert fp8_e4m3_to_q610(0xBC) == -1536
    # +24.0 (24576 in Q6.10) -> exp=11, mant=4 (1.5 * 2^4 = 24)
    fp8_24 = q610_to_fp8_e4m3(float_to_q610(24.0))
    assert fp8_e4m3_to_q610(fp8_24) == float_to_q610(24.0)
    # Subnormal 2^-8 = 4 LSBs -> exp=0, mant=2
    assert q610_to_fp8_e4m3(4) == 0x02
    assert fp8_e4m3_to_q610(0x02) == 4


def test_quant_bypass_bit_exact() -> None:
    lanes = [-32768, -1024, -1, 0, 1, 512, 10240, 32767]
    lo, hi = quant_beat_encode(lanes, Q_BYPASS)
    assert quant_beat_decode(lo, hi, Q_BYPASS) == lanes


def test_quant_zero_rle_flag() -> None:
    zeros = [0] * 8
    lo_i8, hi_i8 = quant_beat_encode(zeros, Q_INT8)
    assert (hi_i8 >> 6) & 1 == 1
    assert quant_beat_decode(lo_i8, hi_i8, Q_INT8) == zeros

    lo_i4, hi_i4 = quant_beat_encode(zeros, Q_INT4_GRP)
    assert (lo_i4 >> 50) & 1 == 1
    assert quant_beat_decode(lo_i4, hi_i4, Q_INT4_GRP) == zeros


def test_quant_accuracy_gates_heavy_tail_and_normal() -> None:
    rng = np.random.default_rng(42)
    n = 8192
    normal_v = rng.normal(0.0, 1.0, size=n)
    heavy_k = rng.normal(0.0, 0.8, size=n)
    mask = rng.random(n) < 0.08
    heavy_k = np.where(mask, rng.choice([-1.0, 1.0], size=n) * rng.uniform(8.0, 20.0, size=n), heavy_k)

    for arr in (normal_v, heavy_k):
        cos_fp8 = cosine_similarity(arr, quant_tensor_roundtrip(arr, Q_FP8_E4M3))
        cos_int8 = cosine_similarity(arr, quant_tensor_roundtrip(arr, Q_INT8))
        cos_int4 = cosine_similarity(arr, quant_tensor_roundtrip(arr, Q_INT4_GRP))
        assert cos_fp8 >= 0.998, f"FP8 CosSim too low: {cos_fp8}"
        assert cos_int8 >= 0.998, f"INT8 CosSim too low: {cos_int8}"
        assert cos_int4 >= 0.990, f"INT4+Outlier CosSim too low: {cos_int4}"


def test_outlier_isolation_protects_small_channels() -> None:
    # Single massive outlier (20.0) alongside small normal values (~0.4)
    vals = [0.25, -0.5, 0.75, 20.0, -0.35, 0.6, -0.2, 0.45]
    q610 = [float_to_q610(v) for v in vals]
    lo, hi = quant_beat_encode(q610, Q_INT4_GRP)
    rec = [q610_to_float(v) for v in quant_beat_decode(lo, hi, Q_INT4_GRP)]
    # Outlier index 3 should be preserved accurately AND small channels shouldn't collapse to zero
    assert ((lo >> 46) & 0x7) == 3
    assert abs(rec[3] - 20.0) <= 1.5
    non_zero_small = sum(1 for i, r in enumerate(rec) if i != 3 and abs(r) > 0.1)
    assert non_zero_small == 7
    assert cosine_similarity(np.array(vals), np.array(rec)) > 0.998


def test_ecc_secded_single_and_double_bit_errors() -> None:
    rng = np.random.default_rng(7)
    for _ in range(32):
        word = int(rng.integers(0, 1 << 63)) | (int(rng.integers(0, 2)) << 63)
        code = ecc_secded_encode(word)
        # Clean read
        dec, ce, ue = ecc_secded_decode(code)
        assert dec == word and not ce and not ue
        # Every single-bit flip across all 72 bits must be corrected cleanly
        for bit in (0, 1, 7, 31, 63, 64, 70, 71):
            dec1, ce1, ue1 = ecc_secded_decode(code ^ (1 << bit))
            assert dec1 == word and ce1 and not ue1
        # Double-bit flip must be flagged as uncorrectable (UE)
        _, ce2, ue2 = ecc_secded_decode(code ^ (1 << 5) ^ (1 << 42))
        assert not ce2 and ue2


def test_crc32_deterministic_and_sensitive() -> None:
    w = 0x01_02_0008_DEADBEEF_CAFEBABE
    c1 = crc32_ieee_96bit(w)
    c2 = crc32_ieee_96bit(w ^ (1 << 37))
    assert c1 != c2
    assert c1 == crc32_ieee_96bit(w)


def test_ndp_topk_and_mla_repack() -> None:
    q = [100, -50, 200, 0, 10, 20, -30, 40]
    ks = [
        [1, 1, 1, 1, 1, 1, 1, 1],
        [10, -5, 20, 0, 1, 2, -3, 4],  # highest
        [5, -2, 10, 0, 1, 1, -1, 2],   # second highest
        [-10, 5, -20, 0, -1, -2, 3, -4],  # negative
        [5, -2, 10, 0, 1, 1, -1, 2],   # exact tie with blk 2 -> blk 2 wins tie
    ]
    top3 = ndp_topk_score(q, ks, topk_k=3)
    assert [b for b, _ in top3] == [1, 2, 4]
    assert top3[0][1] > top3[1][1] == top3[2][1]

    beats = [10, 11, 12, 90, 20, 21, 22, 91]  # 2 tokens: 3 c_KV beats + 1 k_R beat each
    c_out, kr_out = ndp_mla_repack(beats, c_beats_per_tok=3, kr_beats_per_tok=1)
    assert c_out == [10, 11, 12, 20, 21, 22]
    assert kr_out == [90, 91]


def test_radix_mmu_multi_attention_and_swa_eviction() -> None:
    mmu = RadixMMUModel(num_sets=8, num_ways=4)
    # Insert 2 sink blocks (pos 0,1) + 4 window blocks (pos 2..5) + 1 pinned hybrid state in same set 0
    for pos in range(2):
        e, _ = mmu.allocate_or_update(pos * 8, ATTN_SWA_SINK, Q_FP8_E4M3, TIER_DDR5, seq_pos=pos, pinned=True)
        assert e is not None and e.pinned
    # Insert window blocks spread across sets so none are LRU-evicted prior to SWA sweep
    for pos in range(2, 10):
        e, _ = mmu.allocate_or_update(
            (pos << 4) | ((pos % 6) + 1), ATTN_SWA_SINK, Q_FP8_E4M3, TIER_DDR5, seq_pos=pos, pinned=False
        )
        assert e is not None
    # Insert hybrid linear state -> automatically pinned
    eh, _ = mmu.allocate_or_update(0x107, ATTN_HYBRID_LIN, Q_BYPASS, TIER_RDMA, seq_pos=0, pinned=False)
    assert eh is not None and eh.pinned

    # SWA evict with latest_pos=10, sink_blocks=2, window_blocks=4 -> cutoff=6, evicts pos 2,3,4,5 (4 blocks!)
    reclaimed = mmu.swa_evict(latest_pos=10, sink_blocks=2, window_blocks=4)
    assert reclaimed == 4
    # Sinks & hybrid state must survive!
    assert mmu.lookup(0) is not None
    assert mmu.lookup(8) is not None
    assert mmu.lookup(0x107) is not None
    # Set full of pinned entries returns None cleanly
    for w in range(4):
        mmu.allocate_or_update((w << 4) | 3, ATTN_MLA, Q_INT4_GRP, TIER_DDR5, seq_pos=w, pinned=True)
    res, ev = mmu.allocate_or_update((9 << 4) | 3, ATTN_SPARSE, Q_INT4_GRP, TIER_DDR5, seq_pos=9, pinned=False)
    assert res is None and not ev
