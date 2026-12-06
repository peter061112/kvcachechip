// KVC-1000 Multi-Tier Offload Scheduler & DMA Engine (Synthesizable SV)
// Orchestrates all 8 hardware opcodes across:
//   - Radix Prefix MMU (kv_radix_mmu)
//   - Online Quantization & Compression Engine (kv_quant_engine)
//   - L2 Near-Data Attention-Support Engine (kv_ndp_engine)
//   - SECDED ECC Codec (kv_ecc_secded) for DDR5 tier
//   - On-Die SRAM (Tier 1), External DDR5+ECC (Tier 2), RDMA NIC (Tier 3), NVMe-oF (Tier 4)

module kv_tiered_dma (
  input  logic         clk,
  input  logic         rst_n,
  // Command SQ/CQ handshake with kv_csr_cmdq
  input  logic         sq_valid_i,
  output logic         sq_ready_o,
  input  logic [127:0] sq_desc_i,
  output logic         cq_valid_o,
  input  logic         cq_ready_i,
  output logic [63:0]  cq_entry_o,
  output logic         cq_irq_req_o,
  output logic         busy_o,
  // Config & fault controls
  input  logic         ctrl_ecc_en_i,
  input  logic         fault_inj_ecc_1b_i,
  input  logic         fault_inj_ecc_2b_i,
  input  logic         fault_inj_bp_i,
  input  logic [7:0]   ndp_topk_k_i,
  input  logic [7:0]   ndp_mla_c_beats_i,
  input  logic [7:0]   ndp_mla_kr_beats_i,
  // Host/UCIe 128-bit KV Data Streams
  input  logic         host_in_valid_i,
  output logic         host_in_ready_o,
  input  logic [127:0] host_in_data_i,
  output logic         host_out_valid_o,
  input  logic         host_out_ready_i,
  output logic [127:0] host_out_data_o,
  // Radix MMU interface
  output logic         mmu_req_valid_o,
  input  logic         mmu_req_ready_i,
  output logic [1:0]   mmu_req_cmd_o,
  output logic [31:0]  mmu_req_key_o,
  output logic [3:0]   mmu_req_attn_o,
  output logic [3:0]   mmu_req_quant_o,
  output logic [3:0]   mmu_req_tier_o,
  output logic [15:0]  mmu_req_seq_pos_o,
  output logic         mmu_req_pin_o,
  input  logic         mmu_rsp_valid_i,
  output logic         mmu_rsp_ready_o,
  input  logic         mmu_rsp_hit_i,
  input  logic         mmu_rsp_evict_i,
  input  logic         mmu_rsp_full_err_i,
  input  logic [15:0]  mmu_rsp_phys_id_i,
  input  logic [3:0]   mmu_rsp_tier_i,
  input  logic [3:0]   mmu_rsp_attn_i,
  input  logic [3:0]   mmu_rsp_quant_i,
  // Quantization Engine interface
  output logic         q_enc_valid_o,
  input  logic         q_enc_ready_i,
  output logic [3:0]   q_enc_mode_o,
  output logic [127:0] q_enc_data_o,
  input  logic         q_enc_valid_i,
  output logic         q_enc_ready_o,
  input  logic [63:0]  q_enc_lo_i,
  input  logic [63:0]  q_enc_hi_i,
  input  logic [4:0]   q_enc_bytes_i,
  output logic         q_dec_valid_o,
  input  logic         q_dec_ready_i,
  output logic [3:0]   q_dec_mode_o,
  output logic [63:0]  q_dec_lo_o,
  output logic [63:0]  q_dec_hi_o,
  input  logic         q_dec_valid_i,
  output logic         q_dec_ready_o,
  input  logic [127:0] q_dec_data_i,
  // L2 NDP Engine interface
  output logic         ndp_start_o,
  output logic         ndp_mode_mla_o,
  output logic [15:0]  ndp_num_beats_o,
  output logic [7:0]   ndp_topk_k_o,
  output logic [7:0]   ndp_mla_c_o,
  output logic [7:0]   ndp_mla_kr_o,
  input  logic         ndp_done_i,
  input  logic [31:0]  ndp_result_i,
  output logic         ndp_in_valid_o,
  input  logic         ndp_in_ready_i,
  output logic [127:0] ndp_in_data_o,
  input  logic         ndp_out_valid_i,
  output logic         ndp_out_ready_o,
  input  logic [127:0] ndp_out_data_i,
  // Tier 2: External DDR5 Port (72-bit ECC protected)
  output logic         ddr_req_valid_o,
  input  logic         ddr_req_ready_i,
  output logic         ddr_req_we_o,
  output logic [15:0]  ddr_req_addr_o,
  output logic [71:0]  ddr_req_wdata_o,
  input  logic         ddr_rsp_valid_i,
  input  logic [71:0]  ddr_rsp_rdata_i,
  // Tier 3: External RDMA NIC Fabric Port (64-bit)
  output logic         rdma_req_valid_o,
  input  logic         rdma_req_ready_i,
  output logic         rdma_req_we_o,
  output logic [15:0]  rdma_req_addr_o,
  output logic [63:0]  rdma_req_wdata_o,
  input  logic         rdma_rsp_valid_i,
  input  logic [63:0]  rdma_rsp_rdata_i,
  // Tier 4: External NVMe-oF Storage Target Port (64-bit)
  output logic         nvme_req_valid_o,
  input  logic         nvme_req_ready_i,
  output logic         nvme_req_we_o,
  output logic [15:0]  nvme_req_addr_o,
  output logic [63:0]  nvme_req_wdata_o,
  input  logic         nvme_rsp_valid_i,
  input  logic [63:0]  nvme_rsp_rdata_i,
  // Telemetry pulses
  output logic         perf_cmd_done_o,
  output logic         perf_ecc_ce_o,
  output logic         perf_ecc_ue_o,
  output logic [15:0]  perf_bytes_add_o
);

  // Small On-Die SRAM Staging Array (Tier 1: 256 x 64-bit = 2 KB RTL scaled model)
  logic [63:0] sram_mem [0:255];

  // Inline Hamming (72,64) SECDED ECC codec for Tier 2 DDR5
  logic [63:0] ecc_enc_in;
  logic [71:0] ecc_enc_out;
  logic [71:0] ecc_dec_in;
  logic [63:0] ecc_dec_out;
  logic        ecc_dec_ce;
  logic        ecc_dec_ue;

  kv_ecc_secded u_ecc (
    .enc_data_i (ecc_enc_in),
    .enc_code_o (ecc_enc_out),
    .dec_code_i (ecc_dec_in),
    .dec_data_o (ecc_dec_out),
    .dec_ce_o   (ecc_dec_ce),
    .dec_ue_o   (ecc_dec_ue)
  );

  // Latched 1-shot DDR ECC fault injection flags
  logic arm_ecc_1b;
  logic arm_ecc_2b;

  // Latched current command descriptor fields
  logic [7:0]  cur_op;
  logic [3:0]  cur_attn;
  logic [3:0]  cur_quant;
  logic [3:0]  cur_src_tier;
  logic [3:0]  cur_dst_tier;
  logic [7:0]  cur_flags;
  logic [15:0] cur_tag;
  logic [15:0] cur_len;
  logic [31:0] cur_key;
  logic [15:0] cur_seq_pos;
  logic [15:0] cur_remote_meta;

  // Active execution context
  logic [15:0] act_phys_id;
  logic [3:0]  act_tier;
  logic [3:0]  act_attn;
  logic [3:0]  act_quant;
  logic        act_evict;
  logic [15:0] beat_idx;
  logic [63:0] beat_lo_buf;
  logic [63:0] beat_hi_buf;
  logic        half_sel;      // 0 = lo64, 1 = hi64
  logic        ecc_ue_flag;
  logic [7:0]  cq_status;
  logic [31:0] cq_res_val;

  // MLA beat phase tracking for FLAG_MLA_KR_BYPASS
  logic [7:0]  mla_tok_off;
  logic [7:0]  mla_stride;
  assign mla_stride = ((ndp_mla_c_beats_i == 8'd0) ? 8'd1 : ndp_mla_c_beats_i) +
                      ((ndp_mla_kr_beats_i == 8'd0) ? 8'd1 : ndp_mla_kr_beats_i);

  function automatic logic [3:0] eff_quant_mode(
    input logic [3:0] base_q,
    input logic [3:0] attn_m,
    input logic [7:0] flags_b,
    input logic [7:0] tok_off,
    input logic [7:0] c_beats
  );
    begin
      if ((attn_m == kv_pkg::ATTN_MLA) &&
          flags_b[kv_pkg::FLAG_MLA_KR_BYPASS_BIT] &&
          (tok_off >= c_beats) &&
          (base_q != kv_pkg::Q_BYPASS)) begin
        eff_quant_mode = kv_pkg::Q_FP8_E4M3; // Protect MLA k_R RoPE key at FP8
      end else begin
        eff_quant_mode = base_q;
      end
    end
  endfunction

  typedef enum logic [4:0] {
    D_IDLE          = 5'd0,
    D_MMU_REQ       = 5'd1,
    D_MMU_WAIT      = 5'd2,
    // OP_KV_PUT states
    D_PUT_HOST_IN   = 5'd3,
    D_PUT_Q_WAIT    = 5'd4,
    D_PUT_TIER_WR   = 5'd5,
    // OP_KV_GET states
    D_GET_TIER_RD   = 5'd6,
    D_GET_TIER_WAIT = 5'd7,
    D_GET_Q_SEND    = 5'd8,
    D_GET_Q_WAIT    = 5'd9,
    D_GET_HOST_OUT  = 5'd10,
    // OP_TIER_MIGRATE states
    D_MIG_RD_REQ    = 5'd11,
    D_MIG_RD_WAIT   = 5'd12,
    D_MIG_WR_REQ    = 5'd13,
    D_MIG_MMU_UPD   = 5'd14,
    D_MIG_MMU_WAIT  = 5'd15,
    // OP_NDP_TOPK_SCORE & OP_NDP_MLA_REPACK
    D_NDP_START     = 5'd16,
    D_NDP_RUN       = 5'd17,
    // Completion & Error Drain
    D_CQ_PUSH       = 5'd18,
    D_PUT_DRAIN     = 5'd19
  } dstate_t;

  dstate_t     state;
  logic [127:0] host_out_reg;
  logic [15:0]  word_addr;
  logic [3:0]   active_rd_tier;
  logic [3:0]   active_wr_tier;
  logic [63:0]  tier_wr_word;

  // Address mapping: {remote_meta[4:0], phys_block_id[5:0], beat_idx[3:0], half_sel}
  // Local DDR5/SRAM keep high 5 bits zero unless remote meta offset is set on RDMA/NVMe-oF
  logic [4:0] meta_hi;
  logic       _unused_meta;
  assign _unused_meta = |cur_remote_meta[15:5];
  assign meta_hi   = ((active_wr_tier == kv_pkg::TIER_RDMA) || (active_wr_tier == kv_pkg::TIER_NVMEOF) ||
                      (active_rd_tier == kv_pkg::TIER_RDMA) || (active_rd_tier == kv_pkg::TIER_NVMEOF))
                     ? (cur_remote_meta[4:0] | {4'd0, (_unused_meta & 1'b0)}) : 5'd0;
  assign word_addr = {meta_hi, act_phys_id[5:0], beat_idx[3:0], half_sel};

  // Determine active read/write tier & data
  assign active_rd_tier = (state == D_MIG_RD_REQ || state == D_MIG_RD_WAIT) ? act_tier : act_tier;
  assign active_wr_tier = (state == D_MIG_WR_REQ) ? cur_dst_tier : cur_dst_tier;
  assign tier_wr_word   = half_sel ? beat_hi_buf : beat_lo_buf;

  assign ecc_enc_in = tier_wr_word;

  // Apply 1-shot DDR ECC fault injection on read response (models memory bit-flip!)
  always_comb begin
    if (arm_ecc_2b)      ecc_dec_in = ddr_rsp_rdata_i ^ (72'd1 << 7) ^ (72'd1 << 41);
    else if (arm_ecc_1b) ecc_dec_in = ddr_rsp_rdata_i ^ (72'd1 << 19);
    else                 ecc_dec_in = ddr_rsp_rdata_i;
  end

  assign busy_o     = (state != D_IDLE);
  assign sq_ready_o = (state == D_IDLE);

  // MMU outputs
  assign mmu_req_valid_o = (state == D_MMU_REQ) || (state == D_MIG_MMU_UPD);
  assign mmu_req_key_o   = cur_key;
  assign mmu_req_attn_o  = cur_attn;
  assign mmu_req_quant_o = cur_quant;
  assign mmu_req_tier_o  = cur_dst_tier;
  assign mmu_req_seq_pos_o = cur_seq_pos;
  assign mmu_req_pin_o   = cur_flags[kv_pkg::FLAG_PIN_BLOCK_BIT];
  assign mmu_rsp_ready_o = (state == D_MMU_WAIT) || (state == D_MIG_MMU_WAIT);

  always_comb begin
    if (state == D_MIG_MMU_UPD) begin
      mmu_req_cmd_o = 2'd2; // CMD_MIGRATE
    end else begin
      case (cur_op)
        kv_pkg::OP_KV_PUT:        mmu_req_cmd_o = 2'd1; // CMD_ALLOC
        kv_pkg::OP_SWA_EVICT:     mmu_req_cmd_o = 2'd3; // CMD_SWA_EVICT
        default:                  mmu_req_cmd_o = 2'd0; // CMD_LOOKUP
      endcase
    end
  end

  // Quant Engine wiring
  logic [3:0] cur_eff_q_put;
  logic [3:0] cur_eff_q_get;
  assign cur_eff_q_put = eff_quant_mode(cur_quant, cur_attn, cur_flags, mla_tok_off,
                                        (ndp_mla_c_beats_i == 8'd0) ? 8'd1 : ndp_mla_c_beats_i);
  assign cur_eff_q_get = eff_quant_mode(act_quant, act_attn, cur_flags, mla_tok_off,
                                        (ndp_mla_c_beats_i == 8'd0) ? 8'd1 : ndp_mla_c_beats_i);

  assign q_enc_valid_o = (state == D_PUT_HOST_IN) && host_in_valid_i && !fault_inj_bp_i;
  assign q_enc_mode_o  = cur_eff_q_put;
  assign q_enc_data_o  = host_in_data_i;
  assign q_enc_ready_o = (state == D_PUT_Q_WAIT);

  assign q_dec_valid_o = (state == D_GET_Q_SEND);
  assign q_dec_mode_o  = cur_eff_q_get;
  assign q_dec_lo_o    = beat_lo_buf;
  assign q_dec_hi_o    = beat_hi_buf;
  assign q_dec_ready_o = (state == D_GET_Q_WAIT);

  // NDP Engine wiring
  assign ndp_start_o     = (state == D_NDP_START);
  assign ndp_mode_mla_o  = (cur_op == kv_pkg::OP_NDP_MLA_REPACK);
  assign ndp_num_beats_o = cur_len;
  assign ndp_topk_k_o    = ndp_topk_k_i;
  assign ndp_mla_c_o     = ndp_mla_c_beats_i;
  assign ndp_mla_kr_o    = ndp_mla_kr_beats_i;
  assign ndp_in_valid_o  = (state == D_NDP_RUN) && host_in_valid_i && !fault_inj_bp_i;
  assign ndp_in_data_o   = host_in_data_i;
  assign ndp_out_ready_o = (state == D_NDP_RUN) && host_out_ready_i && !fault_inj_bp_i;

  // Host data streams muxed cleanly between PUT/GET/DRAIN and NDP
  always_comb begin
    if (state == D_PUT_HOST_IN) begin
      host_in_ready_o = q_enc_ready_i && !fault_inj_bp_i;
    end else if (state == D_PUT_DRAIN) begin
      host_in_ready_o = 1'b1;
    end else if (state == D_NDP_RUN) begin
      host_in_ready_o = ndp_in_ready_i && !fault_inj_bp_i;
    end else begin
      host_in_ready_o = 1'b0;
    end

    if (state == D_GET_HOST_OUT) begin
      host_out_valid_o = !fault_inj_bp_i;
      host_out_data_o  = host_out_reg;
    end else if (state == D_NDP_RUN) begin
      host_out_valid_o = ndp_out_valid_i && !fault_inj_bp_i;
      host_out_data_o  = ndp_out_data_i;
    end else begin
      host_out_valid_o = 1'b0;
      host_out_data_o  = 128'd0;
    end
  end

  // External Tier Request Drives (DDR5, RDMA, NVMe-oF)
  logic do_tier_wr;
  logic do_tier_rd;
  assign do_tier_wr = (state == D_PUT_TIER_WR) || (state == D_MIG_WR_REQ);
  assign do_tier_rd = (state == D_GET_TIER_RD) || (state == D_MIG_RD_REQ);

  assign ddr_req_valid_o  = (do_tier_wr && (active_wr_tier == kv_pkg::TIER_DDR5)) ||
                            (do_tier_rd && (active_rd_tier == kv_pkg::TIER_DDR5));
  assign ddr_req_we_o     = do_tier_wr;
  assign ddr_req_addr_o   = word_addr;
  assign ddr_req_wdata_o  = ctrl_ecc_en_i ? ecc_enc_out : {8'd0, tier_wr_word};

  assign rdma_req_valid_o = (do_tier_wr && (active_wr_tier == kv_pkg::TIER_RDMA)) ||
                            (do_tier_rd && (active_rd_tier == kv_pkg::TIER_RDMA));
  assign rdma_req_we_o    = do_tier_wr;
  assign rdma_req_addr_o  = word_addr;
  assign rdma_req_wdata_o = tier_wr_word;

  assign nvme_req_valid_o = (do_tier_wr && (active_wr_tier == kv_pkg::TIER_NVMEOF)) ||
                            (do_tier_rd && (active_rd_tier == kv_pkg::TIER_NVMEOF));
  assign nvme_req_we_o    = do_tier_wr;
  assign nvme_req_addr_o  = word_addr;
  assign nvme_req_wdata_o = tier_wr_word;

  // Completion Queue Drive
  assign cq_valid_o   = (state == D_CQ_PUSH);
  assign cq_entry_o   = {cq_res_val, cur_flags, cq_status, cur_tag};
  assign cq_irq_req_o = cur_flags[kv_pkg::FLAG_IRQ_ON_DONE_BIT];

  // Helper: tier write ready
  logic wr_tier_ready;
  always_comb begin
    case (active_wr_tier)
      kv_pkg::TIER_SRAM:   wr_tier_ready = 1'b1;
      kv_pkg::TIER_DDR5:   wr_tier_ready = ddr_req_ready_i;
      kv_pkg::TIER_RDMA:   wr_tier_ready = rdma_req_ready_i;
      kv_pkg::TIER_NVMEOF: wr_tier_ready = nvme_req_ready_i;
      default:             wr_tier_ready = 1'b1;
    endcase
  end

  logic rd_tier_ready;
  always_comb begin
    case (active_rd_tier)
      kv_pkg::TIER_SRAM:   rd_tier_ready = 1'b1;
      kv_pkg::TIER_DDR5:   rd_tier_ready = ddr_req_ready_i;
      kv_pkg::TIER_RDMA:   rd_tier_ready = rdma_req_ready_i;
      kv_pkg::TIER_NVMEOF: rd_tier_ready = nvme_req_ready_i;
      default:             rd_tier_ready = 1'b1;
    endcase
  end

  logic        rd_rsp_valid;
  logic [63:0] rd_rsp_word;
  always_comb begin
    rd_rsp_valid = 1'b0;
    rd_rsp_word  = 64'd0;
    case (active_rd_tier)
      kv_pkg::TIER_SRAM: begin
        rd_rsp_valid = 1'b1;
        rd_rsp_word  = sram_mem[word_addr[7:0]];
      end
      kv_pkg::TIER_DDR5: begin
        rd_rsp_valid = ddr_rsp_valid_i;
        rd_rsp_word  = ctrl_ecc_en_i ? ecc_dec_out : ddr_rsp_rdata_i[63:0];
      end
      kv_pkg::TIER_RDMA: begin
        rd_rsp_valid = rdma_rsp_valid_i;
        rd_rsp_word  = rdma_rsp_rdata_i;
      end
      kv_pkg::TIER_NVMEOF: begin
        rd_rsp_valid = nvme_rsp_valid_i;
        rd_rsp_word  = nvme_rsp_rdata_i;
      end
      default: begin
        rd_rsp_valid = 1'b1;
        rd_rsp_word  = 64'd0;
      end
    endcase
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state            <= D_IDLE;
      arm_ecc_1b       <= 1'b0;
      arm_ecc_2b       <= 1'b0;
      cur_op           <= 8'd0;
      cur_attn         <= 4'd0;
      cur_quant        <= 4'd0;
      cur_src_tier     <= 4'd0;
      cur_dst_tier     <= 4'd0;
      cur_flags        <= 8'd0;
      cur_tag          <= 16'd0;
      cur_len          <= 16'd0;
      cur_key          <= 32'd0;
      cur_seq_pos      <= 16'd0;
      cur_remote_meta  <= 16'd0;
      act_phys_id      <= 16'd0;
      act_tier         <= 4'd0;
      act_attn         <= 4'd0;
      act_quant        <= 4'd0;
      act_evict        <= 1'b0;
      beat_idx         <= 16'd0;
      beat_lo_buf      <= 64'd0;
      beat_hi_buf      <= 64'd0;
      half_sel         <= 1'b0;
      ecc_ue_flag      <= 1'b0;
      cq_status        <= kv_pkg::ST_OK;
      cq_res_val       <= 32'd0;
      host_out_reg     <= 128'd0;
      mla_tok_off      <= 8'd0;
      perf_cmd_done_o  <= 1'b0;
      perf_ecc_ce_o    <= 1'b0;
      perf_ecc_ue_o    <= 1'b0;
      perf_bytes_add_o <= 16'd0;
    end else begin
      perf_cmd_done_o  <= 1'b0;
      perf_ecc_ce_o    <= 1'b0;
      perf_ecc_ue_o    <= 1'b0;
      perf_bytes_add_o <= 16'd0;

      if (fault_inj_ecc_1b_i) arm_ecc_1b <= 1'b1;
      if (fault_inj_ecc_2b_i) arm_ecc_2b <= 1'b1;

      case (state)
        D_IDLE: begin
          if (sq_valid_i) begin
            cur_op          <= sq_desc_i[7:0];
            cur_attn        <= sq_desc_i[11:8];
            cur_quant       <= sq_desc_i[15:12];
            cur_src_tier    <= sq_desc_i[19:16];
            cur_dst_tier    <= sq_desc_i[23:20];
            cur_flags       <= sq_desc_i[31:24];
            cur_tag         <= sq_desc_i[47:32];
            cur_len         <= sq_desc_i[63:48];
            cur_key         <= sq_desc_i[95:64];
            cur_seq_pos     <= sq_desc_i[111:96];
            cur_remote_meta <= sq_desc_i[127:112];
            beat_idx     <= 16'd0;
            half_sel     <= 1'b0;
            ecc_ue_flag  <= 1'b0;
            mla_tok_off  <= 8'd0;
            cq_status    <= kv_pkg::ST_OK;
            cq_res_val   <= 32'd0;

            case (sq_desc_i[7:0])
              kv_pkg::OP_KV_PUT,
              kv_pkg::OP_KV_GET,
              kv_pkg::OP_PREFIX_LOOKUP,
              kv_pkg::OP_TIER_MIGRATE,
              kv_pkg::OP_SWA_EVICT: state <= D_MMU_REQ;
              kv_pkg::OP_NDP_TOPK_SCORE,
              kv_pkg::OP_NDP_MLA_REPACK: state <= D_NDP_START;
              kv_pkg::OP_NOP_FENCE: begin
                cq_status  <= kv_pkg::ST_OK;
                cq_res_val <= 32'd0;
                state      <= D_CQ_PUSH;
              end
              default: begin
                cq_status  <= kv_pkg::ST_INVALID_OP;
                cq_res_val <= 32'd0;
                state      <= D_CQ_PUSH;
              end
            endcase
          end
        end

        D_MMU_REQ: begin
          if (mmu_req_ready_i) begin
            state <= D_MMU_WAIT;
          end
        end

        D_MMU_WAIT: begin
          if (mmu_rsp_valid_i) begin
            act_phys_id <= mmu_rsp_phys_id_i;
            act_tier    <= mmu_rsp_tier_i;
            act_attn    <= mmu_rsp_attn_i;
            act_quant   <= mmu_rsp_quant_i;
            act_evict   <= mmu_rsp_evict_i;

            case (cur_op)
              kv_pkg::OP_PREFIX_LOOKUP: begin
                cq_status  <= mmu_rsp_hit_i ? kv_pkg::ST_OK : kv_pkg::ST_MISS;
                cq_res_val <= {8'd0, mmu_rsp_quant_i, mmu_rsp_tier_i, mmu_rsp_phys_id_i[14:0], mmu_rsp_hit_i};
                state      <= D_CQ_PUSH;
              end

              kv_pkg::OP_SWA_EVICT: begin
                cq_status  <= kv_pkg::ST_OK;
                cq_res_val <= {16'd0, mmu_rsp_phys_id_i};
                state      <= D_CQ_PUSH;
              end

              kv_pkg::OP_KV_PUT: begin
                if (mmu_rsp_full_err_i) begin
                  cq_status  <= kv_pkg::ST_TIER_FULL;
                  cq_res_val <= 32'd0;
                  if (cur_len == 16'd0) state <= D_CQ_PUSH;
                  else                  state <= D_PUT_DRAIN;
                end else if (cur_len == 16'd0) begin
                  cq_status  <= kv_pkg::ST_OK;
                  cq_res_val <= {15'd0, mmu_rsp_evict_i, mmu_rsp_phys_id_i};
                  state      <= D_CQ_PUSH;
                end else begin
                  state <= D_PUT_HOST_IN;
                end
              end

              kv_pkg::OP_KV_GET: begin
                if (!mmu_rsp_hit_i) begin
                  cq_status  <= kv_pkg::ST_MISS;
                  cq_res_val <= 32'd0;
                  state      <= D_CQ_PUSH;
                end else if (cur_len == 16'd0) begin
                  cq_status  <= kv_pkg::ST_OK;
                  cq_res_val <= {12'd0, mmu_rsp_tier_i, mmu_rsp_phys_id_i};
                  state      <= D_CQ_PUSH;
                end else begin
                  half_sel <= 1'b0;
                  state    <= D_GET_TIER_RD;
                end
              end

              kv_pkg::OP_TIER_MIGRATE: begin
                if (!mmu_rsp_hit_i) begin
                  cq_status  <= kv_pkg::ST_MISS;
                  cq_res_val <= 32'd0;
                  state      <= D_CQ_PUSH;
                end else if ((cur_src_tier != kv_pkg::TIER_HOST) && (cur_src_tier != mmu_rsp_tier_i)) begin
                  cq_status  <= kv_pkg::ST_INVALID_OP;
                  cq_res_val <= {12'd0, mmu_rsp_tier_i, mmu_rsp_phys_id_i};
                  state      <= D_CQ_PUSH;
                end else if (cur_len == 16'd0 || (mmu_rsp_tier_i == cur_dst_tier)) begin
                  cq_status  <= kv_pkg::ST_OK;
                  cq_res_val <= {12'd0, cur_dst_tier, mmu_rsp_phys_id_i};
                  state      <= D_CQ_PUSH;
                end else begin
                  half_sel <= 1'b0;
                  state    <= D_MIG_RD_REQ;
                end
              end

              default: state <= D_CQ_PUSH;
            endcase
          end
        end

        // -------------------------------------------------------------------
        // OP_KV_PUT: Host/UCIe -> Online Quantizer -> Destination Tier (+ECC)
        // -------------------------------------------------------------------
        D_PUT_HOST_IN: begin
          if (q_enc_valid_o && q_enc_ready_i) begin
            state <= D_PUT_Q_WAIT;
          end
        end

        D_PUT_Q_WAIT: begin
          if (q_enc_valid_i) begin
            beat_lo_buf      <= q_enc_lo_i;
            beat_hi_buf      <= q_enc_hi_i;
            perf_bytes_add_o <= {11'd0, q_enc_bytes_i};
            half_sel         <= 1'b0;
            if (cur_flags[kv_pkg::FLAG_NO_OFFLOAD_BIT]) begin
              if (beat_idx + 16'd1 >= cur_len) begin
                cq_status  <= kv_pkg::ST_OK;
                cq_res_val <= {15'd0, act_evict, act_phys_id};
                state      <= D_CQ_PUSH;
              end else begin
                beat_idx    <= beat_idx + 16'd1;
                mla_tok_off <= (mla_tok_off + 8'd1 >= mla_stride) ? 8'd0 : (mla_tok_off + 8'd1);
                state       <= D_PUT_HOST_IN;
              end
            end else begin
              state <= D_PUT_TIER_WR;
            end
          end
        end

        D_PUT_TIER_WR: begin
          if (wr_tier_ready) begin
            if (active_wr_tier == kv_pkg::TIER_SRAM) begin
              sram_mem[word_addr[7:0]] <= tier_wr_word;
            end
            if (!half_sel) begin
              half_sel <= 1'b1;
            end else begin
              half_sel <= 1'b0;
              if (beat_idx + 16'd1 >= cur_len) begin
                cq_status  <= kv_pkg::ST_OK;
                cq_res_val <= {15'd0, act_evict, act_phys_id};
                state      <= D_CQ_PUSH;
              end else begin
                beat_idx    <= beat_idx + 16'd1;
                mla_tok_off <= (mla_tok_off + 8'd1 >= mla_stride) ? 8'd0 : (mla_tok_off + 8'd1);
                state       <= D_PUT_HOST_IN;
              end
            end
          end
        end

        // -------------------------------------------------------------------
        // OP_KV_GET: Resident Tier (+ECC check) -> Online Dequantizer -> Host
        // -------------------------------------------------------------------
        D_GET_TIER_RD: begin
          if (rd_tier_ready) begin
            state <= D_GET_TIER_WAIT;
          end
        end

        D_GET_TIER_WAIT: begin
          if (rd_rsp_valid) begin
            // Check DDR5 SECDED ECC flags
            if ((active_rd_tier == kv_pkg::TIER_DDR5) && ctrl_ecc_en_i) begin
              if (arm_ecc_1b) arm_ecc_1b <= 1'b0;
              if (arm_ecc_2b) arm_ecc_2b <= 1'b0;
              if (ecc_dec_ce) perf_ecc_ce_o <= 1'b1;
              if (ecc_dec_ue) begin
                perf_ecc_ue_o <= 1'b1;
                ecc_ue_flag   <= 1'b1;
              end
            end
            perf_bytes_add_o <= 16'd8;

            if (!half_sel) begin
              beat_lo_buf <= rd_rsp_word;
              half_sel    <= 1'b1;
              state       <= D_GET_TIER_RD;
            end else begin
              beat_hi_buf <= rd_rsp_word;
              half_sel    <= 1'b0;
              if (ecc_ue_flag || ((active_rd_tier == kv_pkg::TIER_DDR5) && ctrl_ecc_en_i && ecc_dec_ue)) begin
                // Abort read on uncorrectable double-bit ECC error (prevent silent hallucination!)
                cq_status  <= kv_pkg::ST_ECC_UE;
                cq_res_val <= {12'd0, act_tier, act_phys_id};
                state      <= D_CQ_PUSH;
              end else begin
                state <= D_GET_Q_SEND;
              end
            end
          end
        end

        D_GET_Q_SEND: begin
          if (q_dec_ready_i) begin
            state <= D_GET_Q_WAIT;
          end
        end

        D_GET_Q_WAIT: begin
          if (q_dec_valid_i) begin
            host_out_reg <= q_dec_data_i;
            state        <= D_GET_HOST_OUT;
          end
        end

        D_GET_HOST_OUT: begin
          if (host_out_valid_o && host_out_ready_i) begin
            if (beat_idx + 16'd1 >= cur_len) begin
              cq_status  <= kv_pkg::ST_OK;
              cq_res_val <= {12'd0, act_tier, act_phys_id};
              state      <= D_CQ_PUSH;
            end else begin
              beat_idx    <= beat_idx + 16'd1;
              mla_tok_off <= (mla_tok_off + 8'd1 >= mla_stride) ? 8'd0 : (mla_tok_off + 8'd1);
              half_sel    <= 1'b0;
              state       <= D_GET_TIER_RD;
            end
          end
        end

        // -------------------------------------------------------------------
        // OP_TIER_MIGRATE: Zero-Host Autonomous Tier-to-Tier Copy + MMU Update
        // -------------------------------------------------------------------
        D_MIG_RD_REQ: begin
          if (rd_tier_ready) begin
            state <= D_MIG_RD_WAIT;
          end
        end

        D_MIG_RD_WAIT: begin
          if (rd_rsp_valid) begin
            if ((active_rd_tier == kv_pkg::TIER_DDR5) && ctrl_ecc_en_i) begin
              if (arm_ecc_1b) arm_ecc_1b <= 1'b0;
              if (arm_ecc_2b) arm_ecc_2b <= 1'b0;
              if (ecc_dec_ce) perf_ecc_ce_o <= 1'b1;
              if (ecc_dec_ue) begin
                perf_ecc_ue_o <= 1'b1;
                ecc_ue_flag   <= 1'b1;
              end
            end
            if (!half_sel) beat_lo_buf <= rd_rsp_word;
            else           beat_hi_buf <= rd_rsp_word;
            perf_bytes_add_o <= 16'd8;
            if ((active_rd_tier == kv_pkg::TIER_DDR5) && ctrl_ecc_en_i && ecc_dec_ue) begin
              cq_status  <= kv_pkg::ST_ECC_UE;
              cq_res_val <= {12'd0, act_tier, act_phys_id};
              state      <= D_CQ_PUSH;
            end else begin
              state <= D_MIG_WR_REQ;
            end
          end
        end

        D_MIG_WR_REQ: begin
          if (wr_tier_ready) begin
            if (active_wr_tier == kv_pkg::TIER_SRAM) begin
              sram_mem[word_addr[7:0]] <= tier_wr_word;
            end
            if (!half_sel) begin
              half_sel <= 1'b1;
              state    <= D_MIG_RD_REQ;
            end else begin
              half_sel <= 1'b0;
              if (beat_idx + 16'd1 >= cur_len) begin
                state <= D_MIG_MMU_UPD;
              end else begin
                beat_idx <= beat_idx + 16'd1;
                state    <= D_MIG_RD_REQ;
              end
            end
          end
        end

        D_MIG_MMU_UPD: begin
          if (mmu_req_ready_i) state <= D_MIG_MMU_WAIT;
        end

        D_MIG_MMU_WAIT: begin
          if (mmu_rsp_valid_i) begin
            cq_status  <= kv_pkg::ST_OK;
            cq_res_val <= {12'd0, cur_dst_tier, act_phys_id};
            state      <= D_CQ_PUSH;
          end
        end

        // -------------------------------------------------------------------
        // L2 Near-Data Attention-Support Ops (Top-K Sparse & MLA Repack)
        // -------------------------------------------------------------------
        D_NDP_START: begin
          state <= D_NDP_RUN;
        end

        D_NDP_RUN: begin
          if (ndp_done_i) begin
            cq_status        <= kv_pkg::ST_OK;
            cq_res_val       <= ndp_result_i;
            perf_bytes_add_o <= {cur_len[11:0], 4'd0};
            state            <= D_CQ_PUSH;
          end
        end

        // -------------------------------------------------------------------
        // Drain rejected PUT ingress beats so UCIe stream never desynchronizes
        // -------------------------------------------------------------------
        D_PUT_DRAIN: begin
          if (host_in_valid_i) begin
            if (beat_idx + 16'd1 >= cur_len) begin
              state <= D_CQ_PUSH;
            end else begin
              beat_idx <= beat_idx + 16'd1;
            end
          end
        end

        // -------------------------------------------------------------------
        // Completion Push
        // -------------------------------------------------------------------
        D_CQ_PUSH: begin
          if (cq_ready_i) begin
            perf_cmd_done_o <= 1'b1;
            state           <= D_IDLE;
          end
        end

        default: state <= D_IDLE;
      endcase
    end
  end
endmodule
