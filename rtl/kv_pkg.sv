// KVC-1000 Canonical RTL Constants & Definitions
// Shared verbatim with docs/05-isa-csr-protocol-ras.md, sim/golden.py, and sw/abi.py

`ifndef KV_PKG_SV
`define KV_PKG_SV

/* verilator lint_off UNUSEDPARAM */
package kv_pkg;
  // Identification
  localparam logic [31:0] CHIP_ID_VAL    = 32'h4B56_1000; // "KV1000"
  localparam logic [31:0] VERSION_VAL    = 32'h0001_0200; // v1.2.0 Dual-Chiplet L2 NDP

  // Attention Modes (4-bit)
  localparam logic [3:0] ATTN_GQA        = 4'h0;
  localparam logic [3:0] ATTN_MLA        = 4'h1;
  localparam logic [3:0] ATTN_SWA_SINK   = 4'h2;
  localparam logic [3:0] ATTN_HYBRID_LIN = 4'h3;
  localparam logic [3:0] ATTN_SPARSE     = 4'h4;

  // Quantization / Compression Modes (4-bit)
  localparam logic [3:0] Q_BYPASS        = 4'h0;
  localparam logic [3:0] Q_FP8_E4M3      = 4'h1;
  localparam logic [3:0] Q_INT8          = 4'h2;
  localparam logic [3:0] Q_INT4_GRP      = 4'h3;

  // Memory / Fabric Tiers (4-bit)
  localparam logic [3:0] TIER_HOST       = 4'h0;
  localparam logic [3:0] TIER_SRAM       = 4'h1;
  localparam logic [3:0] TIER_DDR5       = 4'h2;
  localparam logic [3:0] TIER_RDMA       = 4'h3;
  localparam logic [3:0] TIER_NVMEOF     = 4'h4;

  // Command Descriptor Opcodes (8-bit)
  localparam logic [7:0] OP_KV_PUT         = 8'h01;
  localparam logic [7:0] OP_KV_GET         = 8'h02;
  localparam logic [7:0] OP_PREFIX_LOOKUP  = 8'h03;
  localparam logic [7:0] OP_TIER_MIGRATE   = 8'h04;
  localparam logic [7:0] OP_NDP_TOPK_SCORE = 8'h05;
  localparam logic [7:0] OP_NDP_MLA_REPACK = 8'h06;
  localparam logic [7:0] OP_SWA_EVICT      = 8'h07;
  localparam logic [7:0] OP_NOP_FENCE      = 8'h08;

  // Descriptor Flag Bits (W0[31:24])
  localparam int FLAG_PIN_BLOCK_BIT        = 0;
  localparam int FLAG_NO_OFFLOAD_BIT       = 1;
  localparam int FLAG_IRQ_ON_DONE_BIT      = 2;
  localparam int FLAG_MLA_KR_BYPASS_BIT    = 3;

  // Completion Status Codes (8-bit)
  localparam logic [7:0] ST_OK             = 8'h00;
  localparam logic [7:0] ST_MISS           = 8'h01;
  localparam logic [7:0] ST_INVALID_OP     = 8'h02;
  localparam logic [7:0] ST_ECC_UE         = 8'h03;
  localparam logic [7:0] ST_UCIE_FATAL     = 8'h04;
  localparam logic [7:0] ST_TIER_FULL      = 8'h05;
  localparam logic [7:0] ST_TIMEOUT        = 8'h06;

  // MMIO CSR Byte Offsets (12-bit)
  localparam logic [11:0] REG_CHIP_ID           = 12'h000;
  localparam logic [11:0] REG_VERSION           = 12'h004;
  localparam logic [11:0] REG_CTRL              = 12'h008;
  localparam logic [11:0] REG_STATUS            = 12'h00C;
  localparam logic [11:0] REG_SQ_PUSH_W0        = 12'h010;
  localparam logic [11:0] REG_SQ_PUSH_W1        = 12'h014;
  localparam logic [11:0] REG_SQ_PUSH_W2        = 12'h018;
  localparam logic [11:0] REG_SQ_PUSH_W3        = 12'h01C;
  localparam logic [11:0] REG_CQ_POP_W0         = 12'h020;
  localparam logic [11:0] REG_CQ_POP_W1         = 12'h024;
  localparam logic [11:0] REG_SQ_CQ_DEPTH       = 12'h028;
  localparam logic [11:0] REG_FAULT_INJ         = 12'h030;
  localparam logic [11:0] REG_SWA_CFG           = 12'h034;
  localparam logic [11:0] REG_NDP_CFG           = 12'h038;
  localparam logic [11:0] REG_PERF_CMDS         = 12'h040;
  localparam logic [11:0] REG_PERF_PREFIX_HITS  = 12'h044;
  localparam logic [11:0] REG_PERF_PREFIX_MISS  = 12'h048;
  localparam logic [11:0] REG_PERF_UCIE_RETRIES = 12'h04C;
  localparam logic [11:0] REG_PERF_ECC_CE       = 12'h050;
  localparam logic [11:0] REG_PERF_ECC_UE       = 12'h054;
  localparam logic [11:0] REG_PERF_BYTES_XFER   = 12'h058;
  localparam logic [11:0] REG_PERF_CYCLES       = 12'h05C;
  localparam logic [11:0] REG_IRQ_STATUS        = 12'h060;

  // UCIe Virtual Channels
  localparam logic [7:0] UCIE_VC_CTRL   = 8'h00;
  localparam logic [7:0] UCIE_VC_KVDATA = 8'h01;
  localparam logic [7:0] UCIE_VC_NET    = 8'h02;
  localparam logic [7:0] UCIE_VC_SIDE   = 8'h03;
endpackage
/* verilator lint_on UNUSEDPARAM */

`endif
