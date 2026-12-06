"""End-to-end HW/SW Co-Design Tests on BOTH SimBackend and Live Verilator RTL!

Verifies that the exact same user-space driver (KVChipDriver) and inference
connector (KVCacheOffloadConnector) produce bit-exact identical results across:
  - Fast Python functional backend (SimBackend)
  - Live synthesized Verilator SystemVerilog RTL (VerilatorBackend -> kv_chip_top)
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest

from sim.golden import cosine_similarity
from sw.abi import (
    ATTN_GQA,
    ATTN_HYBRID_LIN,
    ATTN_MLA,
    ATTN_SPARSE,
    ATTN_SWA_SINK,
    Q_FP8_E4M3,
    Q_INT4_GRP,
    ST_OK,
    TIER_DDR5,
    TIER_NVMEOF,
    TIER_RDMA,
)
from sw.connector import KVCacheOffloadConnector
from sw.driver import KVChipDriver, SimBackend, VerilatorBackend

ROOT = Path(__file__).resolve().parent.parent.parent
COSIM_BIN = ROOT / "build" / "kv_cosim_server"


def _make_driver(backend_name: str) -> KVChipDriver:
    if backend_name == "sim":
        return KVChipDriver(SimBackend())
    if backend_name == "verilator_rtl":
        assert COSIM_BIN.exists(), f"Missing {COSIM_BIN}; run scripts/run_rtl_verify.sh first"
        return KVChipDriver(VerilatorBackend(COSIM_BIN))
    raise ValueError(backend_name)


@pytest.mark.parametrize("backend_name", ["sim", "verilator_rtl"])
def test_multi_turn_agent_prefix_share_and_cold_tier_migration(backend_name: str) -> None:
    drv = _make_driver(backend_name)
    try:
        conn = KVCacheOffloadConnector(drv, block_elems=32)
        rng = np.random.default_rng(1234)

        # Turn 1: 4 shared prefix blocks (e.g., system prompt + repo context)
        sys_blocks = [[100 + b * 10 + t for t in range(4)] for b in range(4)]
        kv_tensors = [rng.normal(0.0, 0.9, size=32) for _ in range(4)]
        # Inject realistic heavy-tail Key outlier into block 2
        kv_tensors[2][5] = 16.5

        hashes = conn.offload_prefix_blocks(
            session_id="agent_sess_A",
            token_blocks=sys_blocks,
            kv_tensors=kv_tensors,
            attn_mode=ATTN_GQA,
            quant_mode=Q_INT4_GRP,
            dst_tier=TIER_DDR5,
        )
        assert len(hashes) == 4

        # Autonomous demote DDR5 -> RDMA -> NVMe-oF (zero Host data traffic!)
        assert conn.demote_session_to_cold_tier("agent_sess_A", TIER_DDR5, TIER_RDMA) == 4
        assert conn.demote_session_to_cold_tier("agent_sess_A", TIER_RDMA, TIER_NVMEOF) == 4

        # Turn 2: New Agent turn shares first 4 blocks + appends 2 new user-tool blocks
        turn2_blocks = sys_blocks + [[900, 901, 902, 903], [910, 911, 912, 913]]
        n_hit, restored = conn.match_and_restore_prefix(
            turn2_blocks, attn_mode=ATTN_GQA, quant_mode=Q_INT4_GRP
        )
        assert n_hit == 4
        for orig, rec in zip(kv_tensors, restored):
            assert cosine_similarity(orig, rec) >= 0.990

        telem = drv.read_telemetry()
        assert telem["prefix_hits"] >= 8  # 4 hits in migrate + 4 hits in lookup/get
        assert telem["cmds"] >= 16
    finally:
        drv.close()


@pytest.mark.parametrize("backend_name", ["sim", "verilator_rtl"])
def test_mla_mixed_precision_sparse_topk_swa_and_hybrid(backend_name: str) -> None:
    drv = _make_driver(backend_name)
    try:
        conn = KVCacheOffloadConnector(drv, block_elems=32)
        drv.configure_ndp(topk_k=2, mla_c_beats=3, mla_kr_beats=1)
        rng = np.random.default_rng(777)

        # 1. DeepSeek-style MLA offload with k_R FP8 protection (c_KV in INT4, k_R in FP8)
        mla_toks = [[200, 201, 202, 203]]
        mla_vec = rng.normal(0.0, 1.0, size=32)  # 4 beats: 3 c_KV + 1 k_R
        mla_vec[26] = -14.25  # k_R RoPE peak
        conn.offload_prefix_blocks(
            "mla_sess", mla_toks, [mla_vec],
            attn_mode=ATTN_MLA, quant_mode=Q_INT4_GRP, dst_tier=TIER_DDR5, mla_kr_bypass=True
        )
        hits, mla_rec = conn.match_and_restore_prefix(
            mla_toks, attn_mode=ATTN_MLA, quant_mode=Q_INT4_GRP, mla_kr_bypass=True
        )
        assert hits == 1
        assert cosine_similarity(mla_vec, mla_rec[0]) >= 0.995

        # 2. Sparse Attention (NSA/Quest): offload 5 blocks, use L2 NDP Top-2 scorer to fetch ONLY 2!
        sparse_toks = [[300 + b] for b in range(5)]
        sparse_kvs = [rng.normal(0.0, 0.3, size=32) for _ in range(5)]
        # Make block 3 and block 1 strongly aligned with query
        query = np.array([1.5, -1.0, 2.0, 0.5, -0.5, 1.0, -1.5, 0.8])
        sparse_kvs[3] = np.tile(query * 1.8, 4)
        sparse_kvs[1] = np.tile(query * 1.1, 4)
        conn.offload_prefix_blocks(
            "sparse_sess", sparse_toks, sparse_kvs,
            attn_mode=ATTN_SPARSE, quant_mode=Q_FP8_E4M3, dst_tier=TIER_DDR5
        )
        topk_res = conn.sparse_topk_retrieve("sparse_sess", query, topk_k=2, quant_mode=Q_FP8_E4M3)
        assert [blk_idx for blk_idx, _, _ in topk_res] == [3, 1]
        assert cosine_similarity(sparse_kvs[3], topk_res[0][2]) >= 0.998

        # 3. Hybrid Linear State Pinning + SWA-Sink Eviction
        drv.configure_swa(sink_blocks=1, window_blocks=2)
        state_vec = rng.normal(0.0, 1.0, size=32)
        conn.checkpoint_hybrid_linear_state(0x00F01234, state_vec)

        swa_toks = [[400 + b] for b in range(5)]
        swa_kvs = [rng.normal(0.0, 0.8, size=32) for _ in range(5)]
        conn.offload_prefix_blocks(
            "swa_sess", swa_toks, swa_kvs,
            attn_mode=ATTN_SWA_SINK, quant_mode=Q_FP8_E4M3, dst_tier=TIER_DDR5, sink_blocks=1
        )
        reclaimed = drv.swa_evict(latest_pos=5)  # cutoff=3 -> evicts pos 1 & 2, keeps sink 0 and window 3,4
        assert reclaimed == 2
        # Hybrid state & SWA sink 0 must survive!
        hit_h, _, _ = drv.lookup_prefix(0x00F01234)
        assert hit_h is True
    finally:
        drv.close()


def test_sim_and_verilator_rtl_bit_exact_parity_and_report() -> None:
    """Prove SimBackend and live VerilatorBackend return bit-exact identical outputs."""
    sim_drv = _make_driver("sim")
    rtl_drv = _make_driver("verilator_rtl")
    try:
        rng = np.random.default_rng(999)
        vec = rng.normal(0.0, 1.0, size=32)
        vec[4] = 19.25

        for drv in (sim_drv, rtl_drv):
            c = drv.put_kv(0xABCD0001, vec, attn_mode=ATTN_GQA, quant_mode=Q_INT4_GRP, dst_tier=TIER_DDR5)
            assert c.status == ST_OK
            c2 = drv.migrate_tier(0xABCD0001, 32, TIER_DDR5, TIER_RDMA)
            assert c2.status == ST_OK

        cs, rec_sim = sim_drv.get_kv(0xABCD0001, 32, attn_mode=ATTN_GQA, quant_mode=Q_INT4_GRP)
        cr, rec_rtl = rtl_drv.get_kv(0xABCD0001, 32, attn_mode=ATTN_GQA, quant_mode=Q_INT4_GRP)
        assert cs.status == ST_OK and cr.status == ST_OK
        assert rec_sim is not None and rec_rtl is not None
        assert np.array_equal(rec_sim, rec_rtl), "SimBackend vs Verilator RTL output diverged!"

        # Emit deterministic HW/SW co-sim acceptance report
        rtl_telem = rtl_drv.read_telemetry()
        report = {
            "backends_verified": ["SimBackend", "VerilatorBackend (live kv_chip_top RTL)"],
            "bit_exact_sim_vs_rtl_parity": True,
            "int4_outlier_roundtrip_cossim": round(cosine_similarity(vec, rec_rtl), 6),
            "rtl_cosim_telemetry": rtl_telem,
            "all_passed": True,
        }
        out_path = ROOT / "reports" / "sw_cosim_report.json"
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    finally:
        sim_drv.close()
        rtl_drv.close()
