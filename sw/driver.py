"""KVC-1000 User-Space Hardware Driver supporting BOTH:
  1. ``SimBackend``: Fast cycle-free functional emulator built on ``sim/golden.py``
  2. ``VerilatorBackend``: Live RTL co-simulation piped directly into ``build/kv_cosim_server``
     running the actual synthesized dual-chiplet ``kv_chip_top`` SystemVerilog RTL!
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
import subprocess
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from sim.golden import (
    RadixMMUModel,
    array_float_to_q610,
    array_q610_to_float,
    ndp_mla_repack,
    ndp_topk_score,
    pack_lanes_128,
    quant_beat_decode,
    quant_beat_encode,
    unpack_lanes_128,
)
from sw.abi import (
    ATTN_GQA,
    ATTN_MLA,
    ATTN_SPARSE,
    ATTN_SWA_SINK,
    CHIP_ID_VAL,
    CommandDescriptor,
    CompletionEntry,
    FLAG_MLA_KR_BYPASS,
    FLAG_PIN_BLOCK,
    OP_KV_GET,
    OP_KV_PUT,
    OP_NDP_MLA_REPACK,
    OP_NDP_TOPK_SCORE,
    OP_NOP_FENCE,
    OP_PREFIX_LOOKUP,
    OP_SWA_EVICT,
    OP_TIER_MIGRATE,
    Q_BYPASS,
    Q_FP8_E4M3,
    REG_CHIP_ID,
    REG_CTRL,
    REG_FAULT_INJ,
    REG_IRQ_STATUS,
    REG_NDP_CFG,
    REG_PERF_BYTES_XFER,
    REG_PERF_CMDS,
    REG_PERF_CYCLES,
    REG_PERF_ECC_CE,
    REG_PERF_ECC_UE,
    REG_PERF_PREFIX_HITS,
    REG_PERF_PREFIX_MISS,
    REG_PERF_UCIE_RETRIES,
    REG_STATUS,
    REG_SWA_CFG,
    REG_VERSION,
    ST_INVALID_OP,
    ST_MISS,
    ST_OK,
    ST_TIER_FULL,
    TIER_DDR5,
    TIER_HOST,
    TIER_NVMEOF,
    TIER_RDMA,
    TIER_SRAM,
    VERSION_VAL,
)

Beat128 = Tuple[int, int]  # (lo64, hi64)


class DeviceBackend(ABC):
    @abstractmethod
    def reset(self) -> None: ...

    @abstractmethod
    def csr_read(self, addr: int) -> int: ...

    @abstractmethod
    def csr_write(self, addr: int, val: int) -> None: ...

    @abstractmethod
    def exec_descriptor(
        self, desc: CommandDescriptor, in_beats: Sequence[Beat128]
    ) -> Tuple[CompletionEntry, List[Beat128]]: ...

    def close(self) -> None:
        pass


class SimBackend(DeviceBackend):
    """Pure-Python functional backend matching kv_chip_top RTL semantics bit-for-bit."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.mmu = RadixMMUModel(num_sets=16, num_ways=4)
        # tier -> phys_block_id -> list of (enc_lo, enc_hi)
        self.tier_mem: Dict[int, Dict[int, List[Beat128]]] = {
            TIER_SRAM: {},
            TIER_DDR5: {},
            TIER_RDMA: {},
            TIER_NVMEOF: {},
        }
        self.reg_ctrl = 0x00000019
        self.reg_swa_cfg = 0x00100004
        self.reg_ndp_cfg = 0x01030804
        self.reg_irq = 0
        self.perf_cmds = 0
        self.perf_ucie_retries = 0
        self.perf_ecc_ce = 0
        self.perf_ecc_ue = 0
        self.perf_bytes = 0
        self.perf_cycles = 10

    def csr_read(self, addr: int) -> int:
        self.perf_cycles += 1
        table = {
            REG_CHIP_ID: CHIP_ID_VAL,
            REG_VERSION: VERSION_VAL,
            REG_CTRL: self.reg_ctrl,
            REG_STATUS: 0x1D,  # READY | SQ_EMPTY | CQ_EMPTY | UCIE_LINK_UP
            REG_SWA_CFG: self.reg_swa_cfg,
            REG_NDP_CFG: self.reg_ndp_cfg,
            REG_PERF_CMDS: self.perf_cmds,
            REG_PERF_PREFIX_HITS: self.mmu.hits,
            REG_PERF_PREFIX_MISS: self.mmu.misses,
            REG_PERF_UCIE_RETRIES: self.perf_ucie_retries,
            REG_PERF_ECC_CE: self.perf_ecc_ce,
            REG_PERF_ECC_UE: self.perf_ecc_ue,
            REG_PERF_BYTES_XFER: self.perf_bytes,
            REG_PERF_CYCLES: self.perf_cycles,
            REG_IRQ_STATUS: self.reg_irq,
        }
        return table.get(addr, 0)

    def csr_write(self, addr: int, val: int) -> None:
        self.perf_cycles += 1
        if addr == REG_CTRL:
            self.reg_ctrl = val & 0xFFFFFFFF
        elif addr == REG_SWA_CFG:
            self.reg_swa_cfg = val & 0xFFFFFFFF
        elif addr == REG_NDP_CFG:
            self.reg_ndp_cfg = val & 0xFFFFFFFF
        elif addr == REG_IRQ_STATUS:
            self.reg_irq &= ~(val & 0xF)

    def _eff_q(self, base_q: int, attn: int, flags: int, beat_i: int) -> int:
        c_beats = max(1, (self.reg_ndp_cfg >> 16) & 0xFF)
        kr_beats = max(1, (self.reg_ndp_cfg >> 24) & 0xFF)
        tok_off = beat_i % (c_beats + kr_beats)
        if attn == ATTN_MLA and (flags & FLAG_MLA_KR_BYPASS) and tok_off >= c_beats and base_q != Q_BYPASS:
            return Q_FP8_E4M3
        return base_q

    def exec_descriptor(
        self, desc: CommandDescriptor, in_beats: Sequence[Beat128]
    ) -> Tuple[CompletionEntry, List[Beat128]]:
        self.perf_cmds += 1
        self.perf_cycles += 12 + len(in_beats) * 4
        op = desc.opcode
        out_beats: List[Beat128] = []

        if op == OP_NOP_FENCE:
            return CompletionEntry(desc.tag, ST_OK, desc.flags, 0), out_beats

        if op == OP_PREFIX_LOOKUP:
            ent = self.mmu.lookup(desc.prefix_hash)
            if ent is None:
                return CompletionEntry(desc.tag, ST_MISS, desc.flags, 0), out_beats
            res = 1 | ((ent.phys_block_id & 0x7FFF) << 1) | ((ent.tier_loc & 0xF) << 16) | ((ent.quant_mode & 0xF) << 20)
            return CompletionEntry(desc.tag, ST_OK, desc.flags, res), out_beats

        if op == OP_KV_PUT:
            pinned = bool(desc.flags & FLAG_PIN_BLOCK)
            ent, was_ev = self.mmu.allocate_or_update(
                desc.prefix_hash, desc.attn_mode, desc.quant_mode, desc.dst_tier, desc.seq_pos, pinned
            )
            if ent is None:
                return CompletionEntry(desc.tag, ST_TIER_FULL, desc.flags, 0), out_beats
            stored: List[Beat128] = []
            for bi, (lo, hi) in enumerate(in_beats):
                lanes = unpack_lanes_128(lo | (hi << 64))
                qm = self._eff_q(desc.quant_mode, desc.attn_mode, desc.flags, bi)
                enc_lo, enc_hi = quant_beat_encode(lanes, qm)
                stored.append((enc_lo, enc_hi))
                self.perf_bytes += 16 if qm == Q_BYPASS else (8 if qm == Q_FP8_E4M3 else 6)
            self.tier_mem[desc.dst_tier][ent.phys_block_id] = stored
            res = (ent.phys_block_id & 0xFFFF) | ((1 if was_ev else 0) << 16)
            return CompletionEntry(desc.tag, ST_OK, desc.flags, res), out_beats

        if op == OP_KV_GET:
            ent = self.mmu.lookup(desc.prefix_hash)
            if ent is None:
                return CompletionEntry(desc.tag, ST_MISS, desc.flags, 0), out_beats
            stored = self.tier_mem[ent.tier_loc].get(ent.phys_block_id, [])
            for bi in range(desc.length_beats):
                enc_lo, enc_hi = stored[bi] if bi < len(stored) else (0, 0)
                qm = self._eff_q(ent.quant_mode, ent.attn_mode, desc.flags, bi)
                lanes = quant_beat_decode(enc_lo, enc_hi, qm)
                w128 = pack_lanes_128(lanes)
                out_beats.append((w128 & ((1 << 64) - 1), (w128 >> 64) & ((1 << 64) - 1)))
                self.perf_bytes += 16
            res = (ent.phys_block_id & 0xFFFF) | ((ent.tier_loc & 0xF) << 16)
            return CompletionEntry(desc.tag, ST_OK, desc.flags, res), out_beats

        if op == OP_TIER_MIGRATE:
            ent = self.mmu.lookup(desc.prefix_hash)
            if ent is None:
                return CompletionEntry(desc.tag, ST_MISS, desc.flags, 0), out_beats
            if desc.src_tier != TIER_HOST and desc.src_tier != ent.tier_loc:
                return CompletionEntry(desc.tag, ST_INVALID_OP, desc.flags, ent.phys_block_id), out_beats
            data = self.tier_mem[ent.tier_loc].get(ent.phys_block_id, [])
            self.tier_mem[desc.dst_tier][ent.phys_block_id] = list(data)
            ent.tier_loc = desc.dst_tier
            self.perf_bytes += len(data) * 16
            res = (ent.phys_block_id & 0xFFFF) | ((desc.dst_tier & 0xF) << 16)
            return CompletionEntry(desc.tag, ST_OK, desc.flags, res), out_beats

        if op == OP_NDP_TOPK_SCORE:
            topk_k = max(1, min(8, self.reg_ndp_cfg & 0xFF))
            q_lanes = unpack_lanes_128(in_beats[0][0] | (in_beats[0][1] << 64))
            k_cands = [unpack_lanes_128(lo | (hi << 64)) for lo, hi in in_beats[1 : 1 + desc.length_beats]]
            top = ndp_topk_score(q_lanes, k_cands, topk_k)
            for bid, sc in top:
                lo = (bid & 0xFFFF) | ((sc & 0xFFFFFFFF) << 32)
                out_beats.append((lo, 0))
            res = (top[0][0] & 0xFFFF) | ((len(top) & 0xF) << 16)
            return CompletionEntry(desc.tag, ST_OK, desc.flags, res), out_beats

        if op == OP_NDP_MLA_REPACK:
            c_beats = max(1, (self.reg_ndp_cfg >> 16) & 0xFF)
            kr_beats = max(1, (self.reg_ndp_cfg >> 24) & 0xFF)
            flat = [lo | (hi << 64) for lo, hi in in_beats[: desc.length_beats]]
            c_out, kr_out = ndp_mla_repack(flat, c_beats, kr_beats)
            for w in c_out + kr_out:
                out_beats.append((w & ((1 << 64) - 1), (w >> 64) & ((1 << 64) - 1)))
            return CompletionEntry(desc.tag, ST_OK, desc.flags, desc.length_beats), out_beats

        if op == OP_SWA_EVICT:
            sink = self.reg_swa_cfg & 0xFFFF
            win = (self.reg_swa_cfg >> 16) & 0xFFFF
            reclaimed = self.mmu.swa_evict(desc.seq_pos, sink, win)
            return CompletionEntry(desc.tag, ST_OK, desc.flags, reclaimed), out_beats

        return CompletionEntry(desc.tag, ST_INVALID_OP, desc.flags, 0), out_beats


class VerilatorBackend(DeviceBackend):
    """Live RTL Co-Simulation backend communicating with build/kv_cosim_server."""

    def __init__(self, binary_path: Optional[Path] = None) -> None:
        if binary_path is None:
            binary_path = Path(__file__).resolve().parent.parent / "build" / "kv_cosim_server"
        if not binary_path.exists():
            raise FileNotFoundError(
                f"Verilator co-sim binary not found at {binary_path}; run scripts/run_rtl_verify.sh first."
            )
        self._proc = subprocess.Popen(
            [str(binary_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def _rpc(self, line: str) -> str:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(line + "\n")
        self._proc.stdin.flush()
        resp = self._proc.stdout.readline().strip()
        if not resp.startswith("OK"):
            raise RuntimeError(f"Verilator co-sim error for '{line[:40]}': {resp}")
        return resp

    def reset(self) -> None:
        self._rpc("RESET")

    def csr_read(self, addr: int) -> int:
        resp = self._rpc(f"CSR_RD {addr:03x}")
        return int(resp.split()[1], 16)

    def csr_write(self, addr: int, val: int) -> None:
        self._rpc(f"CSR_WR {addr:03x} {val & 0xFFFFFFFF:08x}")

    def exec_descriptor(
        self, desc: CommandDescriptor, in_beats: Sequence[Beat128]
    ) -> Tuple[CompletionEntry, List[Beat128]]:
        w0, w1, w2, w3 = desc.pack_words()
        parts = [f"EXEC {w0:08x} {w1:08x} {w2:08x} {w3:08x} {len(in_beats)}"]
        for lo, hi in in_beats:
            parts.append(f"{lo & ((1<<64)-1):016x} {hi & ((1<<64)-1):016x}")
        resp = self._rpc(" ".join(parts))
        toks = resp.split()
        tag = int(toks[1], 16)
        status = int(toks[2], 16)
        flags = int(toks[3], 16)
        result_val = int(toks[4], 16)
        n_out = int(toks[5])
        out_beats: List[Beat128] = []
        for i in range(n_out):
            lo = int(toks[6 + 2 * i], 16)
            hi = int(toks[6 + 2 * i + 1], 16)
            out_beats.append((lo, hi))
        return CompletionEntry(tag, status, flags, result_val), out_beats

    def close(self) -> None:
        if self._proc.poll() is None:
            try:
                self._rpc("QUIT")
            except Exception:
                pass
            self._proc.terminate()
            self._proc.wait(timeout=5)


class KVChipDriver:
    """High-level user-space driver exposing KVC-1000 MMIO & descriptor operations."""

    def __init__(self, backend: DeviceBackend) -> None:
        self.backend = backend
        self._tag = 1
        chip_id = self.backend.csr_read(REG_CHIP_ID)
        if chip_id != CHIP_ID_VAL:
            raise RuntimeError(f"Unexpected KVC-1000 CHIP_ID: 0x{chip_id:08X}")

    def _next_tag(self) -> int:
        t = self._tag
        self._tag = (self._tag + 1) & 0xFFFF
        if self._tag == 0:
            self._tag = 1
        return t

    @staticmethod
    def tensor_to_beats(arr: np.ndarray) -> List[Beat128]:
        flat = np.asarray(arr, dtype=np.float64).ravel()
        assert len(flat) % 8 == 0, "Tensor length must be a multiple of 8 elements"
        q610 = array_float_to_q610(flat)
        beats: List[Beat128] = []
        for i in range(0, len(q610), 8):
            w128 = pack_lanes_128(q610[i : i + 8].tolist())
            beats.append((w128 & ((1 << 64) - 1), (w128 >> 64) & ((1 << 64) - 1)))
        return beats

    @staticmethod
    def beats_to_tensor(beats: Sequence[Beat128]) -> np.ndarray:
        vals: List[int] = []
        for lo, hi in beats:
            vals.extend(unpack_lanes_128(lo | (hi << 64)))
        return array_q610_to_float(np.array(vals, dtype=np.int16))

    def configure_swa(self, sink_blocks: int, window_blocks: int) -> None:
        self.backend.csr_write(REG_SWA_CFG, ((window_blocks & 0xFFFF) << 16) | (sink_blocks & 0xFFFF))

    def configure_ndp(self, topk_k: int = 4, mla_c_beats: int = 3, mla_kr_beats: int = 1) -> None:
        val = ((mla_kr_beats & 0xFF) << 24) | ((mla_c_beats & 0xFF) << 16) | (8 << 8) | (topk_k & 0xFF)
        self.backend.csr_write(REG_NDP_CFG, val)

    def put_kv(
        self,
        prefix_hash: int,
        tensor: np.ndarray,
        attn_mode: int = ATTN_GQA,
        quant_mode: int = Q_FP8_E4M3,
        dst_tier: int = TIER_DDR5,
        seq_pos: int = 0,
        flags: int = 0,
    ) -> CompletionEntry:
        beats = self.tensor_to_beats(tensor)
        desc = CommandDescriptor(
            opcode=OP_KV_PUT,
            attn_mode=attn_mode,
            quant_mode=quant_mode,
            src_tier=TIER_HOST,
            dst_tier=dst_tier,
            flags=flags,
            tag=self._next_tag(),
            length_beats=len(beats),
            prefix_hash=prefix_hash,
            seq_pos=seq_pos,
        )
        comp, _ = self.backend.exec_descriptor(desc, beats)
        return comp

    def get_kv(
        self,
        prefix_hash: int,
        num_elements: int,
        attn_mode: int = ATTN_GQA,
        quant_mode: int = Q_FP8_E4M3,
        flags: int = 0,
    ) -> Tuple[CompletionEntry, Optional[np.ndarray]]:
        n_beats = num_elements // 8
        desc = CommandDescriptor(
            opcode=OP_KV_GET,
            attn_mode=attn_mode,
            quant_mode=quant_mode,
            src_tier=TIER_DDR5,
            dst_tier=TIER_HOST,
            flags=flags,
            tag=self._next_tag(),
            length_beats=n_beats,
            prefix_hash=prefix_hash,
        )
        comp, out_beats = self.backend.exec_descriptor(desc, [])
        if comp.status != ST_OK:
            return comp, None
        return comp, self.beats_to_tensor(out_beats)

    def lookup_prefix(self, prefix_hash: int) -> Tuple[bool, int, int]:
        desc = CommandDescriptor(
            opcode=OP_PREFIX_LOOKUP,
            tag=self._next_tag(),
            prefix_hash=prefix_hash,
        )
        comp, _ = self.backend.exec_descriptor(desc, [])
        if comp.status != ST_OK:
            return False, 0, 0
        phys_id = (comp.result_val >> 1) & 0x7FFF
        tier = (comp.result_val >> 16) & 0xF
        return True, phys_id, tier

    def migrate_tier(
        self,
        prefix_hash: int,
        num_elements: int,
        src_tier: int,
        dst_tier: int,
    ) -> CompletionEntry:
        desc = CommandDescriptor(
            opcode=OP_TIER_MIGRATE,
            src_tier=src_tier,
            dst_tier=dst_tier,
            tag=self._next_tag(),
            length_beats=num_elements // 8,
            prefix_hash=prefix_hash,
        )
        comp, _ = self.backend.exec_descriptor(desc, [])
        return comp

    def ndp_topk_select(
        self, query_8: np.ndarray, k_summaries: Sequence[np.ndarray], topk_k: int
    ) -> List[Tuple[int, int]]:
        self.configure_ndp(topk_k=topk_k)
        beats = self.tensor_to_beats(query_8)
        for ks in k_summaries:
            beats.extend(self.tensor_to_beats(ks))
        desc = CommandDescriptor(
            opcode=OP_NDP_TOPK_SCORE,
            attn_mode=ATTN_SPARSE,
            src_tier=TIER_HOST,
            dst_tier=TIER_HOST,
            tag=self._next_tag(),
            length_beats=len(k_summaries),
        )
        comp, out_beats = self.backend.exec_descriptor(desc, beats)
        assert comp.status == ST_OK
        res: List[Tuple[int, int]] = []
        for lo, _ in out_beats:
            bid = lo & 0xFFFF
            sc_u = (lo >> 32) & 0xFFFFFFFF
            sc = sc_u - (1 << 32) if sc_u >= (1 << 31) else sc_u
            res.append((bid, sc))
        return res

    def ndp_mla_repack(
        self, interleaved_beats: Sequence[Beat128], c_beats: int, kr_beats: int
    ) -> List[Beat128]:
        self.configure_ndp(mla_c_beats=c_beats, mla_kr_beats=kr_beats)
        desc = CommandDescriptor(
            opcode=OP_NDP_MLA_REPACK,
            attn_mode=ATTN_MLA,
            src_tier=TIER_HOST,
            dst_tier=TIER_HOST,
            tag=self._next_tag(),
            length_beats=len(interleaved_beats),
        )
        comp, out_beats = self.backend.exec_descriptor(desc, interleaved_beats)
        assert comp.status == ST_OK
        return out_beats

    def swa_evict(self, latest_pos: int) -> int:
        desc = CommandDescriptor(
            opcode=OP_SWA_EVICT,
            attn_mode=ATTN_SWA_SINK,
            tag=self._next_tag(),
            seq_pos=latest_pos,
        )
        comp, _ = self.backend.exec_descriptor(desc, [])
        assert comp.status == ST_OK
        return comp.result_val

    def read_telemetry(self) -> Dict[str, int]:
        return {
            "chip_id": self.backend.csr_read(REG_CHIP_ID),
            "version": self.backend.csr_read(REG_VERSION),
            "cmds": self.backend.csr_read(REG_PERF_CMDS),
            "prefix_hits": self.backend.csr_read(REG_PERF_PREFIX_HITS),
            "prefix_misses": self.backend.csr_read(REG_PERF_PREFIX_MISS),
            "ucie_retries": self.backend.csr_read(REG_PERF_UCIE_RETRIES),
            "ecc_ce": self.backend.csr_read(REG_PERF_ECC_CE),
            "ecc_ue": self.backend.csr_read(REG_PERF_ECC_UE),
            "bytes_xfer": self.backend.csr_read(REG_PERF_BYTES_XFER),
            "cycles": self.backend.csr_read(REG_PERF_CYCLES),
        }

    def close(self) -> None:
        self.backend.close()
