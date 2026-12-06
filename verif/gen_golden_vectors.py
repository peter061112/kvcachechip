#!/usr/bin/env python3
"""Generate bit-exact golden verification vectors from sim/golden.py for Verilator RTL TB."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim.golden import (
    Q_BYPASS,
    Q_FP8_E4M3,
    Q_INT4_GRP,
    Q_INT8,
    array_float_to_q610,
    ndp_mla_repack,
    ndp_topk_score,
    pack_lanes_128,
    quant_beat_decode,
    quant_beat_encode,
)


def main() -> int:
    rng = np.random.default_rng(20261207)
    out_dir = ROOT / "verif" / "vectors"
    out_dir.mkdir(parents=True, exist_ok=True)
    vec_file = out_dir / "golden_vectors.txt"

    lines = []

    # 1. Quantization golden vectors: 16 diverse beats x 4 modes = 64 roundtrip vectors
    test_beats = [
        [0, 0, 0, 0, 0, 0, 0, 0],  # Zero-RLE
        [-32768, -1024, -1, 0, 1, 512, 10240, 32767],  # Extremes
        [1, 2, 3, 4, 7, 15, 16, 31],  # Subnormal + boundary
        [256, -512, 768, 20480, -358, 614, -205, 461],  # Heavy-tail Key outlier (20.0)
        [-24576, 300, -400, 500, -600, 700, -800, 900],  # Negative outlier lane 0
        [100, 200, 300, 400, 500, 600, 700, 29000],  # Positive outlier lane 7
    ]
    for _ in range(10):
        vals = rng.normal(0.0, 0.9, size=8)
        if rng.random() < 0.6:
            idx = int(rng.integers(0, 8))
            vals[idx] = float(rng.choice([-1.0, 1.0]) * rng.uniform(8.0, 24.0))
        test_beats.append(array_float_to_q610(vals).tolist())

    for mode in (Q_BYPASS, Q_FP8_E4M3, Q_INT8, Q_INT4_GRP):
        for lanes in test_beats:
            w_in = pack_lanes_128(lanes)
            lo_enc, hi_enc = quant_beat_encode(lanes, mode)
            dec_lanes = quant_beat_decode(lo_enc, hi_enc, mode)
            w_out = pack_lanes_128(dec_lanes)
            in_lo = w_in & ((1 << 64) - 1)
            in_hi = (w_in >> 64) & ((1 << 64) - 1)
            out_lo = w_out & ((1 << 64) - 1)
            out_hi = (w_out >> 64) & ((1 << 64) - 1)
            lines.append(
                f"QUANT {mode} {in_lo:016x} {in_hi:016x} {out_lo:016x} {out_hi:016x}"
            )

    # 2. Top-K Sparse Block Scorer golden case (12 candidates, K=4, with exact ties & negatives)
    q_lanes = [120, -64, 210, -15, 45, 80, -90, 30]
    k_cands = [
        [10, 10, 10, 10, 10, 10, 10, 10],
        [12, -6, 21, -2, 5, 8, -9, 3],      # strong positive
        [6, -3, 10, -1, 2, 4, -4, 1],       # tie candidate A (blk 2)
        [-20, 10, -30, 5, -5, -10, 15, -5], # strongly negative
        [6, -3, 10, -1, 2, 4, -4, 1],       # exact tie candidate B (blk 4 -> loses to blk 2)
        [30, -15, 50, -4, 12, 20, -22, 8],  # highest! (blk 5)
        [0, 0, 0, 0, 0, 0, 0, 0],
        [15, -8, 25, -2, 6, 10, -11, 4],    # #2 (blk 7)
        [12, -6, 21, -2, 5, 8, -9, 3],      # exact tie with blk 1 -> blk 1 beats blk 8
        [-1, -1, -1, -1, -1, -1, -1, -1],
        [4, -2, 8, 0, 1, 3, -3, 1],
        [2, 2, 2, 2, 2, 2, 2, 2],
    ]
    top4 = ndp_topk_score(q_lanes, k_cands, topk_k=4)
    q128 = pack_lanes_128(q_lanes)
    lines.append(
        f"TOPK_HDR 4 {len(k_cands)} {q128 & ((1<<64)-1):016x} {(q128>>64) & ((1<<64)-1):016x}"
    )
    for kc in k_cands:
        k128 = pack_lanes_128(kc)
        lines.append(f"TOPK_K {k128 & ((1<<64)-1):016x} {(k128>>64) & ((1<<64)-1):016x}")
    for blk_id, sc in top4:
        sc_u32 = sc & 0xFFFFFFFF
        lines.append(f"TOPK_EXP {blk_id} {sc_u32:08x}")

    # 3. MLA SoA Repack golden case (3 tokens, c_beats=3, kr_beats=1 -> 12 beats)
    mla_in = [
        (0xA000000000000000 | (i * 0x1111), 0xB000000000000000 | (i * 0x2222))
        for i in range(12)
    ]
    mla_flat = [lo | (hi << 64) for lo, hi in mla_in]
    c_out, kr_out = ndp_mla_repack(mla_flat, c_beats_per_tok=3, kr_beats_per_tok=1)
    lines.append("MLA_HDR 3 1 12")
    for lo, hi in mla_in:
        lines.append(f"MLA_IN {lo:016x} {hi:016x}")
    for w in c_out + kr_out:
        lines.append(f"MLA_EXP {w & ((1<<64)-1):016x} {(w>>64) & ((1<<64)-1):016x}")

    vec_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Generated {len(lines)} golden vector lines -> {vec_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
