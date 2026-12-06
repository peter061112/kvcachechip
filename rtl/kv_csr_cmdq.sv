// KVC-1000 MMIO CSR Bank, Submission/Completion RingBuffers & Telemetry
// Exact register map matching docs/05-isa-csr-protocol-ras.md and sw/abi.py.

module kv_csr_cmdq #(
  parameter int Q_DEPTH = 16
) (
  input  logic         clk,
  input  logic         rst_n,
  // Host MMIO CSR interface (single-cycle read/write)
  input  logic         csr_wr_i,
  input  logic         csr_rd_i,
  input  logic [11:0]  csr_addr_i,
  input  logic [31:0]  csr_wdata_i,
  output logic [31:0]  csr_rdata_o,
  // Submission Queue Pop -> Tiered DMA Engine
  output logic         sq_valid_o,
  input  logic         sq_ready_i,
  output logic [127:0] sq_desc_o,
  // Completion Queue Push <- Tiered DMA Engine
  input  logic         cq_valid_i,
  output logic         cq_ready_o,
  input  logic [63:0]  cq_entry_i,
  input  logic         cq_irq_req_i,
  // Control & config outputs
  output logic         ctrl_enable_o,
  output logic         ctrl_soft_rst_o,
  output logic         ctrl_ecc_en_o,
  output logic         ctrl_ucie_retry_en_o,
  output logic         ctrl_thermal_en_o,
  output logic [15:0]  swa_sink_blocks_o,
  output logic [15:0]  swa_window_blocks_o,
  output logic [7:0]   ndp_topk_k_o,
  output logic [7:0]   ndp_mla_c_beats_o,
  output logic [7:0]   ndp_mla_kr_beats_o,
  // Fault injection outputs (bits [2:0] are 1-shot pulses; bit [3] is level)
  output logic         fault_inj_ucie_crc_o,
  output logic         fault_inj_ecc_1b_o,
  output logic         fault_inj_ecc_2b_o,
  output logic         fault_inj_backpressure_o,
  // Live status & telemetry pulses from datapath
  input  logic         engine_busy_i,
  input  logic         ucie_link_up_i,
  input  logic         perf_cmd_done_i,
  input  logic         perf_prefix_hit_i,
  input  logic         perf_prefix_miss_i,
  input  logic         perf_ucie_retry_i,
  input  logic         perf_ecc_ce_i,
  input  logic         perf_ecc_ue_i,
  input  logic [15:0]  perf_bytes_add_i,
  // Interrupt output
  output logic         irq_o
);

  localparam int PTR_W = $clog2(Q_DEPTH);

  // Control & configuration registers
  logic [31:0] reg_ctrl;
  logic [31:0] reg_swa_cfg;
  logic [31:0] reg_ndp_cfg;
  logic [3:0]  reg_irq_status;
  logic        reg_fault_bp;
  logic        ecc_ce_seen;
  logic        ecc_ue_seen;

  // Staging words for 128-bit descriptor push
  logic [31:0] sq_stage_w0;
  logic [31:0] sq_stage_w1;
  logic [31:0] sq_stage_w2;

  // SQ RingBuffer
  logic [127:0]   sq_mem [0:Q_DEPTH-1];
  logic [PTR_W:0] sq_wr_ptr;
  logic [PTR_W:0] sq_rd_ptr;
  logic [PTR_W:0] sq_count;
  assign sq_count   = sq_wr_ptr - sq_rd_ptr;
  assign sq_valid_o = (sq_count != '0) && ctrl_enable_o;
  assign sq_desc_o  = sq_mem[sq_rd_ptr[PTR_W-1:0]];

  // CQ RingBuffer
  logic [63:0]    cq_mem [0:Q_DEPTH-1];
  logic [PTR_W:0] cq_wr_ptr;
  logic [PTR_W:0] cq_rd_ptr;
  logic [PTR_W:0] cq_count;
  assign cq_count   = cq_wr_ptr - cq_rd_ptr;
  assign cq_ready_o = (cq_count < Q_DEPTH[PTR_W:0]);

  // Performance counters
  logic [31:0] cnt_cmds;
  logic [31:0] cnt_hits;
  logic [31:0] cnt_misses;
  logic [31:0] cnt_ucie_retries;
  logic [31:0] cnt_ecc_ce;
  logic [31:0] cnt_ecc_ue;
  logic [31:0] cnt_bytes;
  logic [31:0] cnt_cycles;

  assign ctrl_enable_o            = reg_ctrl[0];
  assign ctrl_soft_rst_o          = reg_ctrl[1];
  assign ctrl_ecc_en_o            = reg_ctrl[3];
  assign ctrl_ucie_retry_en_o     = reg_ctrl[4];
  assign ctrl_thermal_en_o        = reg_ctrl[5];
  assign swa_sink_blocks_o        = reg_swa_cfg[15:0];
  assign swa_window_blocks_o      = reg_swa_cfg[31:16];
  assign ndp_topk_k_o             = reg_ndp_cfg[7:0];
  assign ndp_mla_c_beats_o        = reg_ndp_cfg[23:16];
  assign ndp_mla_kr_beats_o       = reg_ndp_cfg[31:24];
  assign fault_inj_backpressure_o = reg_fault_bp;
  assign irq_o                    = reg_ctrl[2] && (reg_irq_status != 4'd0);

  logic [31:0] status_word;
  assign status_word = {
    24'd0,
    1'b0,                  // [7] THERMAL_WARN
    ecc_ue_seen,           // [6] ECC_UE_SEEN
    ecc_ce_seen,           // [5] ECC_CE_SEEN
    ucie_link_up_i,        // [4] UCIE_LINK_UP
    (cq_count == '0),      // [3] CQ_EMPTY
    (sq_count == '0),      // [2] SQ_EMPTY
    engine_busy_i,         // [1] BUSY
    ctrl_enable_o          // [0] READY
  };

  // Combinational CSR Read Mux
  always_comb begin
    csr_rdata_o = 32'd0;
    case (csr_addr_i)
      kv_pkg::REG_CHIP_ID:           csr_rdata_o = kv_pkg::CHIP_ID_VAL;
      kv_pkg::REG_VERSION:           csr_rdata_o = kv_pkg::VERSION_VAL;
      kv_pkg::REG_CTRL:              csr_rdata_o = reg_ctrl;
      kv_pkg::REG_STATUS:            csr_rdata_o = status_word;
      kv_pkg::REG_CQ_POP_W0:         csr_rdata_o = (cq_count != '0) ? cq_mem[cq_rd_ptr[PTR_W-1:0]][31:0]  : 32'd0;
      kv_pkg::REG_CQ_POP_W1:         csr_rdata_o = (cq_count != '0) ? cq_mem[cq_rd_ptr[PTR_W-1:0]][63:32] : 32'd0;
      kv_pkg::REG_SQ_CQ_DEPTH:       csr_rdata_o = {{(16-(PTR_W+1)){1'b0}}, cq_count, {(16-(PTR_W+1)){1'b0}}, sq_count};
      kv_pkg::REG_FAULT_INJ:         csr_rdata_o = {28'd0, reg_fault_bp, 3'd0};
      kv_pkg::REG_SWA_CFG:           csr_rdata_o = reg_swa_cfg;
      kv_pkg::REG_NDP_CFG:           csr_rdata_o = reg_ndp_cfg;
      kv_pkg::REG_PERF_CMDS:         csr_rdata_o = cnt_cmds;
      kv_pkg::REG_PERF_PREFIX_HITS:  csr_rdata_o = cnt_hits;
      kv_pkg::REG_PERF_PREFIX_MISS:  csr_rdata_o = cnt_misses;
      kv_pkg::REG_PERF_UCIE_RETRIES: csr_rdata_o = cnt_ucie_retries;
      kv_pkg::REG_PERF_ECC_CE:       csr_rdata_o = cnt_ecc_ce;
      kv_pkg::REG_PERF_ECC_UE:       csr_rdata_o = cnt_ecc_ue;
      kv_pkg::REG_PERF_BYTES_XFER:   csr_rdata_o = cnt_bytes;
      kv_pkg::REG_PERF_CYCLES:       csr_rdata_o = cnt_cycles;
      kv_pkg::REG_IRQ_STATUS:        csr_rdata_o = {28'd0, reg_irq_status};
      default:                       csr_rdata_o = 32'd0;
    endcase
  end

  integer q;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      reg_ctrl             <= 32'h0000_0019; // ENABLE=1, ECC_EN=1, UCIE_RETRY_EN=1
      reg_swa_cfg          <= 32'h0010_0004; // window=16, sink=4
      reg_ndp_cfg          <= 32'h0103_0804; // kr=1, c=3, dim=8, topk=4
      reg_irq_status       <= 4'd0;
      reg_fault_bp         <= 1'b0;
      ecc_ce_seen          <= 1'b0;
      ecc_ue_seen          <= 1'b0;
      sq_stage_w0          <= 32'd0;
      sq_stage_w1          <= 32'd0;
      sq_stage_w2          <= 32'd0;
      sq_wr_ptr            <= '0;
      sq_rd_ptr            <= '0;
      cq_wr_ptr            <= '0;
      cq_rd_ptr            <= '0;
      cnt_cmds             <= 32'd0;
      cnt_hits             <= 32'd0;
      cnt_misses           <= 32'd0;
      cnt_ucie_retries     <= 32'd0;
      cnt_ecc_ce           <= 32'd0;
      cnt_ecc_ue           <= 32'd0;
      cnt_bytes            <= 32'd0;
      cnt_cycles           <= 32'd0;
      fault_inj_ucie_crc_o <= 1'b0;
      fault_inj_ecc_1b_o   <= 1'b0;
      fault_inj_ecc_2b_o   <= 1'b0;
      for (q = 0; q < Q_DEPTH; q = q + 1) begin
        sq_mem[q] <= 128'd0;
        cq_mem[q] <= 64'd0;
      end
    end else begin
      // Auto-clear 1-shot control/fault pulses
      reg_ctrl[1]          <= 1'b0;
      fault_inj_ucie_crc_o <= 1'b0;
      fault_inj_ecc_1b_o   <= 1'b0;
      fault_inj_ecc_2b_o   <= 1'b0;

      cnt_cycles <= cnt_cycles + 32'd1;

      // Telemetry updates
      if (perf_cmd_done_i)    cnt_cmds         <= cnt_cmds + 32'd1;
      if (perf_prefix_hit_i)  cnt_hits         <= cnt_hits + 32'd1;
      if (perf_prefix_miss_i) cnt_misses       <= cnt_misses + 32'd1;
      if (perf_ucie_retry_i) begin
        cnt_ucie_retries  <= cnt_ucie_retries + 32'd1;
        reg_irq_status[2] <= 1'b1;
      end
      if (perf_ecc_ce_i) begin
        cnt_ecc_ce  <= cnt_ecc_ce + 32'd1;
        ecc_ce_seen <= 1'b1;
      end
      if (perf_ecc_ue_i) begin
        cnt_ecc_ue        <= cnt_ecc_ue + 32'd1;
        ecc_ue_seen       <= 1'b1;
        reg_irq_status[1] <= 1'b1;
      end
      if (perf_bytes_add_i != 16'd0) begin
        cnt_bytes <= cnt_bytes + {16'd0, perf_bytes_add_i};
      end

      // SQ pop by DMA engine
      if (sq_valid_o && sq_ready_i) begin
        sq_rd_ptr <= sq_rd_ptr + {{PTR_W{1'b0}}, 1'b1};
      end

      // CQ push by DMA engine
      if (cq_valid_i && cq_ready_o) begin
        cq_mem[cq_wr_ptr[PTR_W-1:0]] <= cq_entry_i;
        cq_wr_ptr                    <= cq_wr_ptr + {{PTR_W{1'b0}}, 1'b1};
        if (cq_irq_req_i) reg_irq_status[0] <= 1'b1;
      end

      // CQ pop on MMIO read of REG_CQ_POP_W1
      if (csr_rd_i && (csr_addr_i == kv_pkg::REG_CQ_POP_W1) && (cq_count != '0)) begin
        cq_rd_ptr <= cq_rd_ptr + {{PTR_W{1'b0}}, 1'b1};
      end

      // MMIO Writes
      if (csr_wr_i) begin
        case (csr_addr_i)
          kv_pkg::REG_CTRL: begin
            reg_ctrl <= csr_wdata_i;
          end
          kv_pkg::REG_SQ_PUSH_W0: sq_stage_w0 <= csr_wdata_i;
          kv_pkg::REG_SQ_PUSH_W1: sq_stage_w1 <= csr_wdata_i;
          kv_pkg::REG_SQ_PUSH_W2: sq_stage_w2 <= csr_wdata_i;
          kv_pkg::REG_SQ_PUSH_W3: begin
            if (sq_count < Q_DEPTH[PTR_W:0]) begin
              sq_mem[sq_wr_ptr[PTR_W-1:0]] <= {csr_wdata_i, sq_stage_w2, sq_stage_w1, sq_stage_w0};
              sq_wr_ptr                    <= sq_wr_ptr + {{PTR_W{1'b0}}, 1'b1};
            end
          end
          kv_pkg::REG_FAULT_INJ: begin
            fault_inj_ucie_crc_o <= csr_wdata_i[0];
            fault_inj_ecc_1b_o   <= csr_wdata_i[1];
            fault_inj_ecc_2b_o   <= csr_wdata_i[2];
            reg_fault_bp         <= csr_wdata_i[3];
          end
          kv_pkg::REG_SWA_CFG: reg_swa_cfg <= csr_wdata_i;
          kv_pkg::REG_NDP_CFG: reg_ndp_cfg <= csr_wdata_i;
          kv_pkg::REG_IRQ_STATUS: begin
            // Write-1-to-clear
            reg_irq_status <= reg_irq_status & (~csr_wdata_i[3:0]);
          end
          default: begin
            // Ignore writes to RO/reserved offsets
          end
        endcase
      end
    end
  end
endmodule
