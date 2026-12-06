// KVC-1000 Dual-Chiplet Top-Level Subsystem (Synthesizable SV)
// Integrates:
//   - IO Chiplet Interface (PCIe6/CXL MMIO + Host 128b KV Stream)
//   - Dual UCIe 2.0 D2D Protocol Bridges (IO->Main & Main->IO with CRC-32 + Credits + Replay)
//   - Main Die Core:
//       * kv_csr_cmdq     (MMIO CSRs, SQ/CQ RingBuffers, Perf Counters, IRQ)
//       * kv_radix_mmu    (Multi-Attention 4-Way Set-Assoc Radix Prefix MMU + SWA-Sink)
//       * kv_quant_engine (Online FP8-E4M3 / INT8 / INT4+Outlier / Zero-RLE Codec)
//       * kv_ndp_engine   (L2 Near-Data Top-K Sparse Scorer & MLA SoA Repack)
//       * kv_tiered_dma   (Tiered Offload Scheduler + SECDED ECC + SRAM/DDR5/RDMA/NVMe-oF)

module kv_chip_top (
  input  logic         clk,
  input  logic         rst_n,
  // IO Chiplet Host MMIO CSR Port (PCIe6 / CXL.io BAR0)
  input  logic         csr_wr_i,
  input  logic         csr_rd_i,
  input  logic [11:0]  csr_addr_i,
  input  logic [31:0]  csr_wdata_i,
  output logic [31:0]  csr_rdata_o,
  output logic         irq_o,
  // IO Chiplet Host Bulk KV Stream Ingress (Host/GPU -> IO Chiplet -> UCIe -> Main Die)
  input  logic         host_in_valid_i,
  output logic         host_in_ready_o,
  input  logic [127:0] host_in_data_i,
  // IO Chiplet Host Bulk KV Stream Egress (Main Die -> UCIe -> IO Chiplet -> Host/GPU)
  output logic         host_out_valid_o,
  input  logic         host_out_ready_i,
  output logic [127:0] host_out_data_o,
  // Main Die Tier 2: DDR5-6400 External Memory Port (72-bit SECDED ECC protected)
  output logic         ddr_req_valid_o,
  input  logic         ddr_req_ready_i,
  output logic         ddr_req_we_o,
  output logic [15:0]  ddr_req_addr_o,
  output logic [71:0]  ddr_req_wdata_o,
  input  logic         ddr_rsp_valid_i,
  input  logic [71:0]  ddr_rsp_rdata_i,
  // Main Die Tier 3: RoCEv2 RDMA NIC Offload Port (64-bit)
  output logic         rdma_req_valid_o,
  input  logic         rdma_req_ready_i,
  output logic         rdma_req_we_o,
  output logic [15:0]  rdma_req_addr_o,
  output logic [63:0]  rdma_req_wdata_o,
  input  logic         rdma_rsp_valid_i,
  input  logic [63:0]  rdma_rsp_rdata_i,
  // Main Die Tier 4: NVMe-oF Storage Offload Port (64-bit)
  output logic         nvme_req_valid_o,
  input  logic         nvme_req_ready_i,
  output logic         nvme_req_we_o,
  output logic [15:0]  nvme_req_addr_o,
  output logic [63:0]  nvme_req_wdata_o,
  input  logic         nvme_rsp_valid_i,
  input  logic [63:0]  nvme_rsp_rdata_i
);

  // Soft-reset combines external rst_n with CSR soft-reset pulse
  logic ctrl_soft_rst;
  logic core_rst_n;
  assign core_rst_n = rst_n && !ctrl_soft_rst;

  // Control, Config, Status & Telemetry interconnects
  logic         ctrl_enable;
  logic         ctrl_ecc_en;
  logic         ctrl_ucie_retry_en;
  logic         ctrl_thermal_en;
  logic [15:0]  swa_sink_blocks;
  logic [15:0]  swa_window_blocks;
  logic [7:0]   ndp_topk_k;
  logic [7:0]   ndp_mla_c_beats;
  logic [7:0]   ndp_mla_kr_beats;
  logic         fault_inj_ucie_crc;
  logic         fault_inj_ecc_1b;
  logic         fault_inj_ecc_2b;
  logic         fault_inj_bp;

  logic         engine_busy;
  logic         ucie_i2m_up;
  logic         ucie_m2i_up;
  logic         ucie_i2m_retry;
  logic         ucie_m2i_retry;
  logic         perf_cmd_done;
  logic         perf_prefix_hit;
  logic         perf_prefix_miss;
  logic         perf_ecc_ce;
  logic         perf_ecc_ue;
  logic [15:0]  perf_bytes_add;

  // SQ / CQ RingBuffer interconnects
  logic         sq_valid;
  logic         sq_ready;
  logic [127:0] sq_desc;
  logic         cq_valid;
  logic         cq_ready;
  logic [63:0]  cq_entry;
  logic         cq_irq_req;

  // Keep thermal control visible without lint warning
  logic _unused_ctrl;
  assign _unused_ctrl = ctrl_enable ^ ctrl_thermal_en;

  kv_csr_cmdq u_csr_cmdq (
    .clk                      (clk),
    .rst_n                    (rst_n),
    .csr_wr_i                 (csr_wr_i),
    .csr_rd_i                 (csr_rd_i),
    .csr_addr_i               (csr_addr_i),
    .csr_wdata_i              (csr_wdata_i),
    .csr_rdata_o              (csr_rdata_o),
    .sq_valid_o               (sq_valid),
    .sq_ready_i               (sq_ready),
    .sq_desc_o                (sq_desc),
    .cq_valid_i               (cq_valid),
    .cq_ready_o               (cq_ready),
    .cq_entry_i               (cq_entry),
    .cq_irq_req_i             (cq_irq_req),
    .ctrl_enable_o            (ctrl_enable),
    .ctrl_soft_rst_o          (ctrl_soft_rst),
    .ctrl_ecc_en_o            (ctrl_ecc_en),
    .ctrl_ucie_retry_en_o     (ctrl_ucie_retry_en),
    .ctrl_thermal_en_o        (ctrl_thermal_en),
    .swa_sink_blocks_o        (swa_sink_blocks),
    .swa_window_blocks_o      (swa_window_blocks),
    .ndp_topk_k_o             (ndp_topk_k),
    .ndp_mla_c_beats_o        (ndp_mla_c_beats),
    .ndp_mla_kr_beats_o       (ndp_mla_kr_beats),
    .fault_inj_ucie_crc_o     (fault_inj_ucie_crc),
    .fault_inj_ecc_1b_o       (fault_inj_ecc_1b),
    .fault_inj_ecc_2b_o       (fault_inj_ecc_2b),
    .fault_inj_backpressure_o (fault_inj_bp),
    .engine_busy_i            (engine_busy),
    .ucie_link_up_i           (ucie_i2m_up && ucie_m2i_up),
    .perf_cmd_done_i          (perf_cmd_done),
    .perf_prefix_hit_i        (perf_prefix_hit),
    .perf_prefix_miss_i       (perf_prefix_miss),
    .perf_ucie_retry_i        (ucie_i2m_retry || ucie_m2i_retry),
    .perf_ecc_ce_i            (perf_ecc_ce),
    .perf_ecc_ue_i            (perf_ecc_ue),
    .perf_bytes_add_i         (perf_bytes_add),
    .irq_o                    (irq_o)
  );

  // -------------------------------------------------------------------------
  // IO Chiplet <-> Main Die UCIe 2.0 D2D Bridges (128b <-> 2x64b Flits)
  // -------------------------------------------------------------------------
  // Direction 1: IO Chiplet Ingress (128b) -> UCIe Bridge -> Main Die Ingress (128b)
  logic         i2m_ser_phase;
  logic [63:0]  i2m_ser_hi_reg;
  logic         i2m_tx_valid;
  logic         i2m_tx_ready;
  logic [63:0]  i2m_tx_data;
  logic         i2m_rx_valid;
  logic         i2m_rx_ready;
  logic [7:0]   i2m_rx_vc;
  logic [63:0]  i2m_rx_data;

  assign i2m_tx_valid    = i2m_ser_phase ? 1'b1 : host_in_valid_i;
  assign i2m_tx_data     = i2m_ser_phase ? i2m_ser_hi_reg : host_in_data_i[63:0];
  assign host_in_ready_o = (!i2m_ser_phase) && i2m_tx_ready;

  always_ff @(posedge clk or negedge core_rst_n) begin
    if (!core_rst_n) begin
      i2m_ser_phase  <= 1'b0;
      i2m_ser_hi_reg <= 64'd0;
    end else begin
      if (!i2m_ser_phase && host_in_valid_i && i2m_tx_ready) begin
        i2m_ser_hi_reg <= host_in_data_i[127:64];
        i2m_ser_phase  <= 1'b1;
      end else if (i2m_ser_phase && i2m_tx_ready) begin
        i2m_ser_phase  <= 1'b0;
      end
    end
  end

  kv_ucie_bridge u_ucie_io2main (
    .clk             (clk),
    .rst_n           (core_rst_n),
    .retry_en_i      (ctrl_ucie_retry_en),
    .fault_inj_crc_i (fault_inj_ucie_crc),
    .tx_valid_i      (i2m_tx_valid),
    .tx_ready_o      (i2m_tx_ready),
    .tx_vc_i         (kv_pkg::UCIE_VC_KVDATA),
    .tx_data_i       (i2m_tx_data),
    .rx_valid_o      (i2m_rx_valid),
    .rx_ready_i      (i2m_rx_ready),
    .rx_vc_o         (i2m_rx_vc),
    .rx_data_o       (i2m_rx_data),
    .link_up_o       (ucie_i2m_up),
    .retry_pulse_o   (ucie_i2m_retry)
  );

  // Main Die Deserializer (2x64b -> 128b)
  logic         i2m_des_phase;
  logic [63:0]  i2m_des_lo_reg;
  logic         main_in_valid;
  logic         main_in_ready;
  logic [127:0] main_in_data;

  assign main_in_valid = i2m_des_phase && i2m_rx_valid;
  assign main_in_data  = {i2m_rx_data, i2m_des_lo_reg};
  assign i2m_rx_ready  = i2m_des_phase ? main_in_ready : 1'b1;

  always_ff @(posedge clk or negedge core_rst_n) begin
    if (!core_rst_n) begin
      i2m_des_phase  <= 1'b0;
      i2m_des_lo_reg <= 64'd0;
    end else begin
      if (!i2m_des_phase && i2m_rx_valid) begin
        i2m_des_lo_reg <= i2m_rx_data;
        i2m_des_phase  <= 1'b1;
      end else if (i2m_des_phase && i2m_rx_valid && main_in_ready) begin
        i2m_des_phase  <= 1'b0;
      end
    end
  end

  // Direction 2: Main Die Egress (128b) -> UCIe Bridge -> IO Chiplet Egress (128b)
  logic         main_out_valid;
  logic         main_out_ready;
  logic [127:0] main_out_data;

  logic         m2i_ser_phase;
  logic [63:0]  m2i_ser_hi_reg;
  logic         m2i_tx_valid;
  logic         m2i_tx_ready;
  logic [63:0]  m2i_tx_data;
  logic         m2i_rx_valid;
  logic         m2i_rx_ready;
  logic [7:0]   m2i_rx_vc;
  logic [63:0]  m2i_rx_data;

  assign m2i_tx_valid   = m2i_ser_phase ? 1'b1 : main_out_valid;
  assign m2i_tx_data    = m2i_ser_phase ? m2i_ser_hi_reg : main_out_data[63:0];
  assign main_out_ready = (!m2i_ser_phase) && m2i_tx_ready;

  always_ff @(posedge clk or negedge core_rst_n) begin
    if (!core_rst_n) begin
      m2i_ser_phase  <= 1'b0;
      m2i_ser_hi_reg <= 64'd0;
    end else begin
      if (!m2i_ser_phase && main_out_valid && m2i_tx_ready) begin
        m2i_ser_hi_reg <= main_out_data[127:64];
        m2i_ser_phase  <= 1'b1;
      end else if (m2i_ser_phase && m2i_tx_ready) begin
        m2i_ser_phase  <= 1'b0;
      end
    end
  end

  kv_ucie_bridge u_ucie_main2io (
    .clk             (clk),
    .rst_n           (core_rst_n),
    .retry_en_i      (ctrl_ucie_retry_en),
    .fault_inj_crc_i (1'b0),
    .tx_valid_i      (m2i_tx_valid),
    .tx_ready_o      (m2i_tx_ready),
    .tx_vc_i         (kv_pkg::UCIE_VC_KVDATA),
    .tx_data_i       (m2i_tx_data),
    .rx_valid_o      (m2i_rx_valid),
    .rx_ready_i      (m2i_rx_ready),
    .rx_vc_o         (m2i_rx_vc),
    .rx_data_o       (m2i_rx_data),
    .link_up_o       (ucie_m2i_up),
    .retry_pulse_o   (ucie_m2i_retry)
  );

  // IO Chiplet Egress Deserializer (2x64b -> 128b)
  logic        m2i_des_phase;
  logic [63:0] m2i_des_lo_reg;

  assign host_out_valid_o = m2i_des_phase && m2i_rx_valid;
  assign host_out_data_o  = {m2i_rx_data, m2i_des_lo_reg};
  assign m2i_rx_ready     = m2i_des_phase ? host_out_ready_i : 1'b1;

  always_ff @(posedge clk or negedge core_rst_n) begin
    if (!core_rst_n) begin
      m2i_des_phase  <= 1'b0;
      m2i_des_lo_reg <= 64'd0;
    end else begin
      if (!m2i_des_phase && m2i_rx_valid) begin
        m2i_des_lo_reg <= m2i_rx_data;
        m2i_des_phase  <= 1'b1;
      end else if (m2i_des_phase && m2i_rx_valid && host_out_ready_i) begin
        m2i_des_phase  <= 1'b0;
      end
    end
  end

  // Tie off VC monitoring wires cleanly
  logic [7:0] _unused_vc;
  assign _unused_vc = i2m_rx_vc ^ m2i_rx_vc ^ {7'd0, _unused_ctrl};

  // -------------------------------------------------------------------------
  // Main Die Subsystems: Radix MMU, Online Quantizer, L2 NDP, Tiered DMA
  // -------------------------------------------------------------------------
  logic        mmu_req_valid, mmu_req_ready;
  logic [1:0]  mmu_req_cmd;
  logic [31:0] mmu_req_key;
  logic [3:0]  mmu_req_attn, mmu_req_quant, mmu_req_tier;
  logic [15:0] mmu_req_seq_pos;
  logic        mmu_req_pin;
  logic        mmu_rsp_valid, mmu_rsp_ready;
  logic        mmu_rsp_hit, mmu_rsp_evict, mmu_rsp_full_err;
  logic [15:0] mmu_rsp_phys_id;
  logic [3:0]  mmu_rsp_tier, mmu_rsp_attn, mmu_rsp_quant;

  kv_radix_mmu u_radix_mmu (
    .clk                 (clk),
    .rst_n               (core_rst_n),
    .req_valid_i         (mmu_req_valid),
    .req_ready_o         (mmu_req_ready),
    .req_cmd_i           (mmu_req_cmd),
    .req_key_i           (mmu_req_key),
    .req_attn_mode_i     (mmu_req_attn),
    .req_quant_mode_i    (mmu_req_quant),
    .req_tier_i          (mmu_req_tier),
    .req_seq_pos_i       (mmu_req_seq_pos),
    .req_pin_i           (mmu_req_pin),
    .swa_sink_blocks_i   (swa_sink_blocks),
    .swa_window_blocks_i (swa_window_blocks),
    .rsp_valid_o         (mmu_rsp_valid),
    .rsp_ready_i         (mmu_rsp_ready),
    .rsp_hit_o           (mmu_rsp_hit),
    .rsp_evict_o         (mmu_rsp_evict),
    .rsp_full_err_o      (mmu_rsp_full_err),
    .rsp_phys_id_o       (mmu_rsp_phys_id),
    .rsp_tier_o          (mmu_rsp_tier),
    .rsp_attn_mode_o     (mmu_rsp_attn),
    .rsp_quant_mode_o    (mmu_rsp_quant),
    .perf_hit_pulse_o    (perf_prefix_hit),
    .perf_miss_pulse_o   (perf_prefix_miss)
  );

  logic         q_enc_in_v, q_enc_in_r, q_enc_out_v, q_enc_out_r;
  logic [3:0]   q_enc_mode;
  logic [127:0] q_enc_in_d;
  logic [63:0]  q_enc_lo, q_enc_hi;
  logic [4:0]   q_enc_bytes;
  logic         q_dec_in_v, q_dec_in_r, q_dec_out_v, q_dec_out_r;
  logic [3:0]   q_dec_mode;
  logic [63:0]  q_dec_lo, q_dec_hi;
  logic [127:0] q_dec_out_d;

  kv_quant_engine u_quant_engine (
    .clk         (clk),
    .rst_n       (core_rst_n),
    .enc_valid_i (q_enc_in_v),
    .enc_ready_o (q_enc_in_r),
    .enc_mode_i  (q_enc_mode),
    .enc_data_i  (q_enc_in_d),
    .enc_valid_o (q_enc_out_v),
    .enc_ready_i (q_enc_out_r),
    .enc_lo_o    (q_enc_lo),
    .enc_hi_o    (q_enc_hi),
    .enc_bytes_o (q_enc_bytes),
    .dec_valid_i (q_dec_in_v),
    .dec_ready_o (q_dec_in_r),
    .dec_mode_i  (q_dec_mode),
    .dec_lo_i    (q_dec_lo),
    .dec_hi_i    (q_dec_hi),
    .dec_valid_o (q_dec_out_v),
    .dec_ready_i (q_dec_out_r),
    .dec_data_o  (q_dec_out_d)
  );

  logic         ndp_start, ndp_mode_mla, ndp_busy, ndp_done;
  logic [15:0]  ndp_num_beats;
  logic [7:0]   ndp_k, ndp_c, ndp_kr;
  logic [31:0]  ndp_result;
  logic         ndp_in_v, ndp_in_r, ndp_out_v, ndp_out_r;
  logic [127:0] ndp_in_d, ndp_out_d;

  kv_ndp_engine u_ndp_engine (
    .clk              (clk),
    .rst_n            (core_rst_n),
    .start_i          (ndp_start),
    .mode_mla_i       (ndp_mode_mla),
    .num_beats_i      (ndp_num_beats),
    .topk_k_i         (ndp_k),
    .mla_c_beats_i    (ndp_c),
    .mla_kr_beats_i   (ndp_kr),
    .busy_o           (ndp_busy),
    .done_o           (ndp_done),
    .result_summary_o (ndp_result),
    .in_valid_i       (ndp_in_v),
    .in_ready_o       (ndp_in_r),
    .in_data_i        (ndp_in_d),
    .out_valid_o      (ndp_out_v),
    .out_ready_i      (ndp_out_r),
    .out_data_o       (ndp_out_d)
  );

  logic dma_busy;
  assign engine_busy = dma_busy || ndp_busy || (|_unused_vc & 1'b0);

  kv_tiered_dma u_tiered_dma (
    .clk                (clk),
    .rst_n              (core_rst_n),
    .sq_valid_i         (sq_valid),
    .sq_ready_o         (sq_ready),
    .sq_desc_i          (sq_desc),
    .cq_valid_o         (cq_valid),
    .cq_ready_i         (cq_ready),
    .cq_entry_o         (cq_entry),
    .cq_irq_req_o       (cq_irq_req),
    .busy_o             (dma_busy),
    .ctrl_ecc_en_i      (ctrl_ecc_en),
    .fault_inj_ecc_1b_i (fault_inj_ecc_1b),
    .fault_inj_ecc_2b_i (fault_inj_ecc_2b),
    .fault_inj_bp_i     (fault_inj_bp),
    .ndp_topk_k_i       (ndp_topk_k),
    .ndp_mla_c_beats_i  (ndp_mla_c_beats),
    .ndp_mla_kr_beats_i (ndp_mla_kr_beats),
    .host_in_valid_i    (main_in_valid),
    .host_in_ready_o    (main_in_ready),
    .host_in_data_i     (main_in_data),
    .host_out_valid_o   (main_out_valid),
    .host_out_ready_i   (main_out_ready),
    .host_out_data_o    (main_out_data),
    .mmu_req_valid_o    (mmu_req_valid),
    .mmu_req_ready_i    (mmu_req_ready),
    .mmu_req_cmd_o      (mmu_req_cmd),
    .mmu_req_key_o      (mmu_req_key),
    .mmu_req_attn_o     (mmu_req_attn),
    .mmu_req_quant_o    (mmu_req_quant),
    .mmu_req_tier_o     (mmu_req_tier),
    .mmu_req_seq_pos_o  (mmu_req_seq_pos),
    .mmu_req_pin_o      (mmu_req_pin),
    .mmu_rsp_valid_i    (mmu_rsp_valid),
    .mmu_rsp_ready_o    (mmu_rsp_ready),
    .mmu_rsp_hit_i      (mmu_rsp_hit),
    .mmu_rsp_evict_i    (mmu_rsp_evict),
    .mmu_rsp_full_err_i (mmu_rsp_full_err),
    .mmu_rsp_phys_id_i  (mmu_rsp_phys_id),
    .mmu_rsp_tier_i     (mmu_rsp_tier),
    .mmu_rsp_attn_i     (mmu_rsp_attn),
    .mmu_rsp_quant_i    (mmu_rsp_quant),
    .q_enc_valid_o      (q_enc_in_v),
    .q_enc_ready_i      (q_enc_in_r),
    .q_enc_mode_o       (q_enc_mode),
    .q_enc_data_o       (q_enc_in_d),
    .q_enc_valid_i      (q_enc_out_v),
    .q_enc_ready_o      (q_enc_out_r),
    .q_enc_lo_i         (q_enc_lo),
    .q_enc_hi_i         (q_enc_hi),
    .q_enc_bytes_i      (q_enc_bytes),
    .q_dec_valid_o      (q_dec_in_v),
    .q_dec_ready_i      (q_dec_in_r),
    .q_dec_mode_o       (q_dec_mode),
    .q_dec_lo_o         (q_dec_lo),
    .q_dec_hi_o         (q_dec_hi),
    .q_dec_valid_i      (q_dec_out_v),
    .q_dec_ready_o      (q_dec_out_r),
    .q_dec_data_i       (q_dec_out_d),
    .ndp_start_o        (ndp_start),
    .ndp_mode_mla_o     (ndp_mode_mla),
    .ndp_num_beats_o    (ndp_num_beats),
    .ndp_topk_k_o       (ndp_k),
    .ndp_mla_c_o        (ndp_c),
    .ndp_mla_kr_o       (ndp_kr),
    .ndp_done_i         (ndp_done),
    .ndp_result_i       (ndp_result),
    .ndp_in_valid_o     (ndp_in_v),
    .ndp_in_ready_i     (ndp_in_r),
    .ndp_in_data_o      (ndp_in_d),
    .ndp_out_valid_i    (ndp_out_v),
    .ndp_out_ready_o    (ndp_out_r),
    .ndp_out_data_i     (ndp_out_d),
    .ddr_req_valid_o    (ddr_req_valid_o),
    .ddr_req_ready_i    (ddr_req_ready_i),
    .ddr_req_we_o       (ddr_req_we_o),
    .ddr_req_addr_o     (ddr_req_addr_o),
    .ddr_req_wdata_o    (ddr_req_wdata_o),
    .ddr_rsp_valid_i    (ddr_rsp_valid_i),
    .ddr_rsp_rdata_i    (ddr_rsp_rdata_i),
    .rdma_req_valid_o   (rdma_req_valid_o),
    .rdma_req_ready_i   (rdma_req_ready_i),
    .rdma_req_we_o      (rdma_req_we_o),
    .rdma_req_addr_o    (rdma_req_addr_o),
    .rdma_req_wdata_o   (rdma_req_wdata_o),
    .rdma_rsp_valid_i   (rdma_rsp_valid_i),
    .rdma_rsp_rdata_i   (rdma_rsp_rdata_i),
    .nvme_req_valid_o   (nvme_req_valid_o),
    .nvme_req_ready_i   (nvme_req_ready_i),
    .nvme_req_we_o      (nvme_req_we_o),
    .nvme_req_addr_o    (nvme_req_addr_o),
    .nvme_req_wdata_o   (nvme_req_wdata_o),
    .nvme_rsp_valid_i   (nvme_rsp_valid_i),
    .nvme_rsp_rdata_i   (nvme_rsp_rdata_i),
    .perf_cmd_done_o    (perf_cmd_done),
    .perf_ecc_ce_o      (perf_ecc_ce),
    .perf_ecc_ue_o      (perf_ecc_ue),
    .perf_bytes_add_o   (perf_bytes_add)
  );
endmodule
