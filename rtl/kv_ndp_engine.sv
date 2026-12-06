// KVC-1000 L2 Near-Data Lightweight Attention-Support Engine (Synthesizable SV)
// Two hardware primitives (bit-exact with sim/golden.py):
//   1) OP_NDP_TOPK_SCORE (mode_i == 0):
//      First input beat latches 8x16b Query vector Q; subsequent `num_beats_i` beats
//      carry candidate K_summary vectors (block_id = 0..N-1). Computes exact signed 32b
//      dot product Q . K_sum[b] per cycle and maintains sorted Top-K (K <= 8) with
//      deterministic tie-breaking (higher score wins; lower block_id breaks ties).
//      Streams out K packed 128b beats: {64'd0, score_s32[31:0], 16'd0, block_id[15:0]}.
//   2) OP_NDP_MLA_REPACK (mode_i == 1):
//      Buffers interleaved MLA beats [c_KV (c_beats) | k_R (kr_beats)] per token
//      and streams out contiguous SoA [all_c_KV | all_k_R] beats.

module kv_ndp_engine #(
  parameter int MAX_K        = 8,
  parameter int MLA_BUF_SIZE = 32
) (
  input  logic         clk,
  input  logic         rst_n,
  // Start command
  input  logic         start_i,
  input  logic         mode_mla_i,     // 0 = Top-K Sparse Scorer, 1 = MLA SoA Repack
  input  logic [15:0]  num_beats_i,    // TopK: # candidate K beats; MLA: total input beats
  input  logic [7:0]   topk_k_i,       // 1..MAX_K
  input  logic [7:0]   mla_c_beats_i,  // c_KV beats per token
  input  logic [7:0]   mla_kr_beats_i, // k_R beats per token
  output logic         busy_o,
  output logic         done_o,
  output logic [31:0]  result_summary_o,
  // Input 128-bit beat stream
  input  logic         in_valid_i,
  output logic         in_ready_o,
  input  logic [127:0] in_data_i,
  // Output 128-bit beat stream
  output logic         out_valid_o,
  input  logic         out_ready_i,
  output logic [127:0] out_data_o
);

  typedef enum logic [2:0] {
    N_IDLE      = 3'd0,
    N_TOPK_Q    = 3'd1,
    N_TOPK_SCAN = 3'd2,
    N_TOPK_EMIT = 3'd3,
    N_MLA_LOAD  = 3'd4,
    N_MLA_EMIT  = 3'd5
  } nstate_t;

  nstate_t     state;
  logic [15:0] beat_cnt;
  logic [15:0] total_beats;
  logic [3:0]  eff_k;
  logic [3:0]  emit_idx;

  // Query vector register (8 x signed 16-bit)
  logic signed [15:0] q_vec [0:7];

  // Sorted Top-K register array (index 0 = highest score)
  logic               tk_valid [0:MAX_K-1];
  logic [15:0]        tk_id    [0:MAX_K-1];
  logic signed [31:0] tk_score [0:MAX_K-1];

  // MLA staging buffer (up to MLA_BUF_SIZE beats)
  logic [127:0] mla_buf [0:MLA_BUF_SIZE-1];
  logic [7:0]   c_bpt;
  logic [7:0]   kr_bpt;
  logic [7:0]   stride_bpt;
  logic [5:0]   mla_emit_tok;
  logic [7:0]   mla_emit_off;
  logic         mla_phase_kr;
  logic [5:0]   mla_num_toks;

  // Combinational 8-lane signed dot product Q . K
  logic signed [31:0] dot_score;
  always_comb begin
    logic signed [31:0] acc;
    logic signed [31:0] prod;
    logic signed [15:0] k_lane;
    int                 i;
    acc    = 32'sd0;
    prod   = 32'sd0;
    k_lane = 16'sd0;
    for (i = 0; i < 8; i = i + 1) begin
      k_lane = $signed(in_data_i[16*i +: 16]);
      prod   = $signed(q_vec[i]) * $signed(k_lane);
      acc    = acc + prod;
    end
    dot_score = acc;
  end

  // Combinational Top-K sorted insertion step
  logic               next_tk_valid [0:MAX_K-1];
  logic [15:0]        next_tk_id    [0:MAX_K-1];
  logic signed [31:0] next_tk_score [0:MAX_K-1];

  always_comb begin
    logic               inserted;
    logic               better;
    logic               carry_v;
    logic [15:0]        carry_id;
    logic signed [31:0] carry_sc;
    int                 j;

    inserted = 1'b0;
    better   = 1'b0;
    carry_v  = 1'b0;
    carry_id = 16'd0;
    carry_sc = 32'sd0;

    for (j = 0; j < MAX_K; j = j + 1) begin
      if (!inserted) begin
        better = (!tk_valid[j]) ||
                 (dot_score > tk_score[j]) ||
                 ((dot_score == tk_score[j]) && (beat_cnt < tk_id[j]));
        if (better) begin
          next_tk_valid[j] = 1'b1;
          next_tk_id[j]    = beat_cnt;
          next_tk_score[j] = dot_score;
          carry_v          = tk_valid[j];
          carry_id         = tk_id[j];
          carry_sc         = tk_score[j];
          inserted         = 1'b1;
        end else begin
          next_tk_valid[j] = tk_valid[j];
          next_tk_id[j]    = tk_id[j];
          next_tk_score[j] = tk_score[j];
        end
      end else begin
        next_tk_valid[j] = carry_v;
        next_tk_id[j]    = carry_id;
        next_tk_score[j] = carry_sc;
        carry_v          = tk_valid[j];
        carry_id         = tk_id[j];
        carry_sc         = tk_score[j];
      end
    end
  end

  assign busy_o      = (state != N_IDLE);
  assign in_ready_o  = (state == N_TOPK_Q) || (state == N_TOPK_SCAN) || (state == N_MLA_LOAD);
  assign out_valid_o = (state == N_TOPK_EMIT) || (state == N_MLA_EMIT);

  // Compute MLA SoA read address (5-bit index into 32-entry staging buffer)
  logic [4:0] mla_rd_addr;
  always_comb begin
    if (!mla_phase_kr) begin
      mla_rd_addr = (mla_emit_tok[4:0] * stride_bpt[4:0]) + mla_emit_off[4:0];
    end else begin
      mla_rd_addr = (mla_emit_tok[4:0] * stride_bpt[4:0]) + c_bpt[4:0] + mla_emit_off[4:0];
    end
  end

  always_comb begin
    if (state == N_TOPK_EMIT) begin
      out_data_o = {64'd0, tk_score[emit_idx[2:0]], 16'd0, tk_id[emit_idx[2:0]]};
    end else if (state == N_MLA_EMIT) begin
      out_data_o = mla_buf[mla_rd_addr];
    end else begin
      out_data_o = 128'd0;
    end
  end

  integer m;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state            <= N_IDLE;
      beat_cnt         <= 16'd0;
      total_beats      <= 16'd0;
      eff_k            <= 4'd1;
      emit_idx         <= 4'd0;
      done_o           <= 1'b0;
      result_summary_o <= 32'd0;
      c_bpt            <= 8'd1;
      kr_bpt           <= 8'd1;
      stride_bpt       <= 8'd2;
      mla_emit_tok     <= 6'd0;
      mla_emit_off     <= 8'd0;
      mla_phase_kr     <= 1'b0;
      mla_num_toks     <= 6'd0;
      for (m = 0; m < 8; m = m + 1) begin
        q_vec[m]    <= 16'sd0;
        tk_valid[m] <= 1'b0;
        tk_id[m]    <= 16'd0;
        tk_score[m] <= 32'sd0;
      end
      for (m = 0; m < MLA_BUF_SIZE; m = m + 1) begin
        mla_buf[m] <= 128'd0;
      end
    end else begin
      done_o <= 1'b0;

      case (state)
        N_IDLE: begin
          if (start_i) begin
            beat_cnt    <= 16'd0;
            total_beats <= num_beats_i;
            emit_idx    <= 4'd0;
            if (!mode_mla_i) begin
              // Clamp K to [1, min(MAX_K, num_beats_i)]
              if (topk_k_i == 8'd0)                eff_k <= 4'd1;
              else if ({8'd0, topk_k_i} > num_beats_i) eff_k <= (num_beats_i > 16'd8) ? 4'd8 : num_beats_i[3:0];
              else if (topk_k_i > 8'd8)            eff_k <= 4'd8;
              else                                 eff_k <= topk_k_i[3:0];
              for (m = 0; m < MAX_K; m = m + 1) begin
                tk_valid[m] <= 1'b0;
                tk_id[m]    <= 16'd0;
                tk_score[m] <= 32'sd0;
              end
              state <= N_TOPK_Q;
            end else begin
              c_bpt      <= (mla_c_beats_i == 8'd0) ? 8'd1 : mla_c_beats_i;
              kr_bpt     <= (mla_kr_beats_i == 8'd0) ? 8'd1 : mla_kr_beats_i;
              stride_bpt <= ((mla_c_beats_i == 8'd0) ? 8'd1 : mla_c_beats_i) +
                            ((mla_kr_beats_i == 8'd0) ? 8'd1 : mla_kr_beats_i);
              mla_emit_tok <= 6'd0;
              mla_emit_off <= 8'd0;
              mla_phase_kr <= 1'b0;
              state        <= N_MLA_LOAD;
            end
          end
        end

        N_TOPK_Q: begin
          if (in_valid_i) begin
            for (m = 0; m < 8; m = m + 1) begin
              q_vec[m] <= $signed(in_data_i[16*m +: 16]);
            end
            beat_cnt <= 16'd0;
            if (total_beats == 16'd0) begin
              done_o           <= 1'b1;
              result_summary_o <= 32'd0;
              state            <= N_IDLE;
            end else begin
              state <= N_TOPK_SCAN;
            end
          end
        end

        N_TOPK_SCAN: begin
          if (in_valid_i) begin
            for (m = 0; m < MAX_K; m = m + 1) begin
              tk_valid[m] <= next_tk_valid[m];
              tk_id[m]    <= next_tk_id[m];
              tk_score[m] <= next_tk_score[m];
            end
            if (beat_cnt + 16'd1 >= total_beats) begin
              emit_idx <= 4'd0;
              state    <= N_TOPK_EMIT;
            end else begin
              beat_cnt <= beat_cnt + 16'd1;
            end
          end
        end

        N_TOPK_EMIT: begin
          if (out_ready_i) begin
            if (emit_idx + 4'd1 >= eff_k) begin
              done_o           <= 1'b1;
              result_summary_o <= {12'd0, eff_k, tk_id[0]};
              state            <= N_IDLE;
            end else begin
              emit_idx <= emit_idx + 4'd1;
            end
          end
        end

        N_MLA_LOAD: begin
          if (in_valid_i) begin
            mla_buf[beat_cnt[4:0]] <= in_data_i;
            if (beat_cnt + 16'd1 >= total_beats) begin
              // Compute token count = total_beats / stride_bpt (small loop-free shift/sub handled on emit)
              beat_cnt     <= 16'd0;
              mla_emit_tok <= 6'd0;
              mla_emit_off <= 8'd0;
              mla_phase_kr <= 1'b0;
              // Exact token count for stride in 2..16 via simple bounded division (synthesizes cleanly for 5-bit)
              mla_num_toks <= 6'(total_beats[7:0] / stride_bpt);
              state        <= N_MLA_EMIT;
            end else begin
              beat_cnt <= beat_cnt + 16'd1;
            end
          end
        end

        N_MLA_EMIT: begin
          if (out_ready_i) begin
            if (!mla_phase_kr) begin
              if (mla_emit_off + 8'd1 < c_bpt) begin
                mla_emit_off <= mla_emit_off + 8'd1;
              end else if (mla_emit_tok + 6'd1 < mla_num_toks) begin
                mla_emit_off <= 8'd0;
                mla_emit_tok <= mla_emit_tok + 6'd1;
              end else begin
                mla_emit_off <= 8'd0;
                mla_emit_tok <= 6'd0;
                mla_phase_kr <= 1'b1;
              end
            end else begin
              if (mla_emit_off + 8'd1 < kr_bpt) begin
                mla_emit_off <= mla_emit_off + 8'd1;
              end else if (mla_emit_tok + 6'd1 < mla_num_toks) begin
                mla_emit_off <= 8'd0;
                mla_emit_tok <= mla_emit_tok + 6'd1;
              end else begin
                done_o           <= 1'b1;
                result_summary_o <= {16'd0, total_beats};
                state            <= N_IDLE;
              end
            end
          end
        end

        default: state <= N_IDLE;
      endcase
    end
  end
endmodule
