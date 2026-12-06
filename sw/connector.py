"""vLLM / SGLang / Mooncake-Style KVCacheOffloadConnector built on KVChipDriver.

Demonstrates end-to-end multi-turn Agent session prefix sharing, MLA mixed-precision
offload/restore, SWA+Sink eviction, Hybrid Linear state pinning, Sparse Top-K retrieval,
and autonomous DDR5 -> RDMA -> NVMe-oF tiering on BOTH SimBackend and live Verilator RTL.
"""

from __future__ import annotations

import hashlib
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from sw.abi import (
    ATTN_GQA,
    ATTN_HYBRID_LIN,
    ATTN_MLA,
    ATTN_SPARSE,
    ATTN_SWA_SINK,
    FLAG_MLA_KR_BYPASS,
    FLAG_PIN_BLOCK,
    Q_BYPASS,
    Q_FP8_E4M3,
    Q_INT4_GRP,
    ST_OK,
    TIER_DDR5,
    TIER_NVMEOF,
    TIER_RDMA,
    TIER_SRAM,
)
from sw.driver import KVChipDriver


def prefix_block_hash(parent_hash: int, token_ids: Sequence[int], layer_id: int = 0) -> int:
    """Deterministic rolling 32-bit Radix prefix hash for a KV block."""
    h = hashlib.blake2b(digest_size=4)
    h.update(parent_hash.to_bytes(4, "little"))
    h.update(layer_id.to_bytes(2, "little"))
    for tid in token_ids:
        h.update(int(tid).to_bytes(4, "little", signed=False))
    return int.from_bytes(h.digest(), "little")


class KVCacheOffloadConnector:
    """Drop-in vLLM/SGLang/Mooncake-style KV Connector offloading to KVC-1000."""

    def __init__(self, driver: KVChipDriver, block_elems: int = 32) -> None:
        assert block_elems % 8 == 0
        self.driver = driver
        self.block_elems = block_elems
        self.session_hashes: Dict[str, List[int]] = {}
        # Store per-block K_summary (8-element centroid) for Sparse NSA/Quest demo
        self.sparse_summaries: Dict[int, np.ndarray] = {}

    def offload_prefix_blocks(
        self,
        session_id: str,
        token_blocks: Sequence[Sequence[int]],
        kv_tensors: Sequence[np.ndarray],
        attn_mode: int = ATTN_GQA,
        quant_mode: int = Q_INT4_GRP,
        dst_tier: int = TIER_DDR5,
        sink_blocks: int = 0,
        mla_kr_bypass: bool = False,
    ) -> List[int]:
        """Offload a sequence of KV blocks to KVC-1000 with rolling Radix prefix hashing."""
        parent = 0
        hashes: List[int] = []
        for idx, (toks, kv) in enumerate(zip(token_blocks, kv_tensors)):
            h = prefix_block_hash(parent, toks)
            flags = 0
            if attn_mode == ATTN_SWA_SINK and idx < sink_blocks:
                flags |= FLAG_PIN_BLOCK
            if attn_mode == ATTN_HYBRID_LIN:
                flags |= FLAG_PIN_BLOCK
            if attn_mode == ATTN_MLA and mla_kr_bypass:
                flags |= FLAG_MLA_KR_BYPASS

            comp = self.driver.put_kv(
                prefix_hash=h,
                tensor=kv,
                attn_mode=attn_mode,
                quant_mode=quant_mode,
                dst_tier=dst_tier,
                seq_pos=idx,
                flags=flags,
            )
            if comp.status != ST_OK:
                raise RuntimeError(f"KVC-1000 offload failed at block {idx}: status=0x{comp.status:02x}")
            hashes.append(h)
            if attn_mode == ATTN_SPARSE:
                # Store compact 8-element block summary centroid
                reshaped = np.asarray(kv, dtype=np.float64).reshape(-1, 8)
                self.sparse_summaries[h] = reshaped.mean(axis=0)
            parent = h
        self.session_hashes[session_id] = hashes
        return hashes

    def match_and_restore_prefix(
        self,
        token_blocks: Sequence[Sequence[int]],
        attn_mode: int = ATTN_GQA,
        quant_mode: int = Q_INT4_GRP,
        mla_kr_bypass: bool = False,
    ) -> Tuple[int, List[np.ndarray]]:
        """Walk rolling Radix prefix hash; restore all contiguous cached blocks from KVC-1000."""
        parent = 0
        restored: List[np.ndarray] = []
        flags = FLAG_MLA_KR_BYPASS if (attn_mode == ATTN_MLA and mla_kr_bypass) else 0
        for toks in token_blocks:
            h = prefix_block_hash(parent, toks)
            hit, _, _ = self.driver.lookup_prefix(h)
            if not hit:
                break
            comp, tensor = self.driver.get_kv(
                prefix_hash=h,
                num_elements=self.block_elems,
                attn_mode=attn_mode,
                quant_mode=quant_mode,
                flags=flags,
            )
            if comp.status != ST_OK or tensor is None:
                break
            restored.append(tensor)
            parent = h
        return len(restored), restored

    def demote_session_to_cold_tier(
        self, session_id: str, src_tier: int = TIER_DDR5, dst_tier: int = TIER_NVMEOF
    ) -> int:
        """Autonomously demote a paused Agent session across tiers (zero Host data traffic!)."""
        hashes = self.session_hashes.get(session_id, [])
        migrated = 0
        for h in hashes:
            comp = self.driver.migrate_tier(h, self.block_elems, src_tier, dst_tier)
            if comp.status == ST_OK:
                migrated += 1
        return migrated

    def sparse_topk_retrieve(
        self,
        session_id: str,
        query_8: np.ndarray,
        topk_k: int = 2,
        quant_mode: int = Q_INT4_GRP,
    ) -> List[Tuple[int, int, np.ndarray]]:
        """L2 Near-Data Sparse Retrieval: score summaries on-chip, then fetch ONLY Top-K blocks!"""
        hashes = self.session_hashes[session_id]
        summaries = [self.sparse_summaries[h] for h in hashes]
        winners = self.driver.ndp_topk_select(query_8, summaries, topk_k=topk_k)
        fetched: List[Tuple[int, int, np.ndarray]] = []
        for blk_idx, score in winners:
            comp, tensor = self.driver.get_kv(
                prefix_hash=hashes[blk_idx],
                num_elements=self.block_elems,
                attn_mode=ATTN_SPARSE,
                quant_mode=quant_mode,
            )
            assert comp.status == ST_OK and tensor is not None
            fetched.append((blk_idx, score, tensor))
        return fetched

    def checkpoint_hybrid_linear_state(self, state_key: int, recurrent_state: np.ndarray) -> int:
        """Pin fixed-size recurrent state (ATTN_HYBRID_LIN) in fast SRAM/DDR5."""
        comp = self.driver.put_kv(
            prefix_hash=state_key,
            tensor=recurrent_state,
            attn_mode=ATTN_HYBRID_LIN,
            quant_mode=Q_BYPASS,
            dst_tier=TIER_SRAM,
            flags=FLAG_PIN_BLOCK,
        )
        assert comp.status == ST_OK
        return comp.result_val & 0xFFFF
