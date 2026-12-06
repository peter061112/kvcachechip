"""Canonical HW/SW ABI for KVC-1000 matching rtl/kv_pkg.sv and docs/05 verbatim."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

CHIP_ID_VAL = 0x4B561000
VERSION_VAL = 0x00010200

# Attention Modes
ATTN_GQA = 0x0
ATTN_MLA = 0x1
ATTN_SWA_SINK = 0x2
ATTN_HYBRID_LIN = 0x3
ATTN_SPARSE = 0x4

# Quantization Modes
Q_BYPASS = 0x0
Q_FP8_E4M3 = 0x1
Q_INT8 = 0x2
Q_INT4_GRP = 0x3

# Tiers
TIER_HOST = 0x0
TIER_SRAM = 0x1
TIER_DDR5 = 0x2
TIER_RDMA = 0x3
TIER_NVMEOF = 0x4

# Opcodes
OP_KV_PUT = 0x01
OP_KV_GET = 0x02
OP_PREFIX_LOOKUP = 0x03
OP_TIER_MIGRATE = 0x04
OP_NDP_TOPK_SCORE = 0x05
OP_NDP_MLA_REPACK = 0x06
OP_SWA_EVICT = 0x07
OP_NOP_FENCE = 0x08

# Flags (W0[31:24])
FLAG_PIN_BLOCK = 1 << 0
FLAG_NO_OFFLOAD = 1 << 1
FLAG_IRQ_ON_DONE = 1 << 2
FLAG_MLA_KR_BYPASS = 1 << 3

# Status Codes
ST_OK = 0x00
ST_MISS = 0x01
ST_INVALID_OP = 0x02
ST_ECC_UE = 0x03
ST_UCIE_FATAL = 0x04
ST_TIER_FULL = 0x05
ST_TIMEOUT = 0x06

# MMIO CSR Byte Offsets
REG_CHIP_ID = 0x000
REG_VERSION = 0x004
REG_CTRL = 0x008
REG_STATUS = 0x00C
REG_SQ_PUSH_W0 = 0x010
REG_SQ_PUSH_W1 = 0x014
REG_SQ_PUSH_W2 = 0x018
REG_SQ_PUSH_W3 = 0x01C
REG_CQ_POP_W0 = 0x020
REG_CQ_POP_W1 = 0x024
REG_SQ_CQ_DEPTH = 0x028
REG_FAULT_INJ = 0x030
REG_SWA_CFG = 0x034
REG_NDP_CFG = 0x038
REG_PERF_CMDS = 0x040
REG_PERF_PREFIX_HITS = 0x044
REG_PERF_PREFIX_MISS = 0x048
REG_PERF_UCIE_RETRIES = 0x04C
REG_PERF_ECC_CE = 0x050
REG_PERF_ECC_UE = 0x054
REG_PERF_BYTES_XFER = 0x058
REG_PERF_CYCLES = 0x05C
REG_IRQ_STATUS = 0x060


@dataclass(frozen=True)
class CommandDescriptor:
    opcode: int
    attn_mode: int = ATTN_GQA
    quant_mode: int = Q_FP8_E4M3
    src_tier: int = TIER_HOST
    dst_tier: int = TIER_DDR5
    flags: int = 0
    tag: int = 1
    length_beats: int = 0
    prefix_hash: int = 0
    seq_pos: int = 0
    remote_meta: int = 0

    def pack_words(self) -> Tuple[int, int, int, int]:
        w0 = (
            (self.opcode & 0xFF)
            | ((self.attn_mode & 0xF) << 8)
            | ((self.quant_mode & 0xF) << 12)
            | ((self.src_tier & 0xF) << 16)
            | ((self.dst_tier & 0xF) << 20)
            | ((self.flags & 0xFF) << 24)
        )
        w1 = (self.tag & 0xFFFF) | ((self.length_beats & 0xFFFF) << 16)
        w2 = self.prefix_hash & 0xFFFFFFFF
        w3 = (self.seq_pos & 0xFFFF) | ((self.remote_meta & 0xFFFF) << 16)
        return w0, w1, w2, w3


@dataclass(frozen=True)
class CompletionEntry:
    tag: int
    status: int
    flags: int
    result_val: int
