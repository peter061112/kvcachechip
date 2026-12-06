// KVC-1000 Multi-Attention 4-Way Set-Associative Radix Prefix MMU
// Supports:
//   - ATTN_GQA, ATTN_MLA, ATTN_SWA_SINK, ATTN_HYBRID_LIN, ATTN_SPARSE
//   - CMD_LOOKUP    (2'd0): Fast prefix hash lookup + LRU stamp update
//   - CMD_ALLOC     (2'd1): Update existing / fill free / LRU unpinned evict / ST_TIER_FULL
//                           Automatically pins ATTN_HYBRID_LIN & FLAG_PIN_BLOCK entries
//   - CMD_MIGRATE   (2'd2): Atomic tier_loc update on existing prefix hash
//   - CMD_SWA_EVICT (2'd3): Hardware sweep invalidating unpinned ATTN_SWA_SINK blocks
//                           with seq_pos >= sink_blocks && seq_pos < cutoff

module kv_radix_mmu #(
  parameter int NUM_SETS = 16,
  parameter int NUM_WAYS = 4
) (
  input  logic        clk,
  input  logic        rst_n,
  // Command handshake
  input  logic        req_valid_i,
  output logic        req_ready_o,
  input  logic [1:0]  req_cmd_i,       // 0=LOOKUP, 1=ALLOC, 2=MIGRATE, 3=SWA_EVICT
  input  logic [31:0] req_key_i,
  input  logic [3:0]  req_attn_mode_i,
  input  logic [3:0]  req_quant_mode_i,
  input  logic [3:0]  req_tier_i,
  input  logic [15:0] req_seq_pos_i,
  input  logic        req_pin_i,
  input  logic [15:0] swa_sink_blocks_i,
  input  logic [15:0] swa_window_blocks_i,
  // Response handshake
  output logic        rsp_valid_o,
  input  logic        rsp_ready_i,
  output logic        rsp_hit_o,
  output logic        rsp_evict_o,
  output logic        rsp_full_err_o,
  output logic [15:0] rsp_phys_id_o,   // phys_block_id or reclaimed_count for SWA_EVICT
  output logic [3:0]  rsp_tier_o,
  output logic [3:0]  rsp_attn_mode_o,
  output logic [3:0]  rsp_quant_mode_o,
  // Perf pulse outputs
  output logic        perf_hit_pulse_o,
  output logic        perf_miss_pulse_o
);

  localparam int SET_BITS = $clog2(NUM_SETS);
  localparam int TOT_ENTRIES = NUM_SETS * NUM_WAYS;

  // Flat directory arrays (clean Yosys + Verilator synthesis)
  logic        ent_valid   [0:TOT_ENTRIES-1];
  logic        ent_pinned  [0:TOT_ENTRIES-1];
  logic [31:0] ent_tag     [0:TOT_ENTRIES-1];
  logic [3:0]  ent_tier    [0:TOT_ENTRIES-1];
  logic [3:0]  ent_attn    [0:TOT_ENTRIES-1];
  logic [3:0]  ent_quant   [0:TOT_ENTRIES-1];
  logic [15:0] ent_seq_pos [0:TOT_ENTRIES-1];
  logic [15:0] ent_lru     [0:TOT_ENTRIES-1];

  logic [15:0] lru_clock;

  // State machine for single-cycle normal ops vs multi-cycle SWA sweep
  typedef enum logic [1:0] {
    S_IDLE      = 2'd0,
    S_SWA_SWEEP = 2'd1,
    S_RSP       = 2'd2
  } state_t;

  state_t      state;
  logic [5:0]  sweep_idx;
  logic [15:0] sweep_cutoff;
  logic [15:0] sweep_sink;
  logic [15:0] sweep_reclaimed;

  assign req_ready_o = (state == S_IDLE);

  // Combinational set lookup helpers for the active request
  logic [SET_BITS-1:0] req_set;
  assign req_set = req_key_i[SET_BITS-1:0];

  logic        hit_found;
  logic [1:0]  hit_way;
  logic        free_found;
  logic [1:0]  free_way;
  logic        unpin_found;
  logic [1:0]  victim_way;

  always_comb begin
    int         w;
    logic [5:0] idx;
    logic [15:0] min_lru;

    hit_found   = 1'b0;
    hit_way     = 2'd0;
    free_found  = 1'b0;
    free_way    = 2'd0;
    unpin_found = 1'b0;
    victim_way  = 2'd0;
    min_lru     = 16'hFFFF;
    idx         = 6'd0;

    for (w = 0; w < NUM_WAYS; w = w + 1) begin
      idx = {req_set, w[1:0]};
      if (ent_valid[idx] && (ent_tag[idx] == req_key_i) && !hit_found) begin
        hit_found = 1'b1;
        hit_way   = w[1:0];
      end
      if (!ent_valid[idx] && !free_found) begin
        free_found = 1'b1;
        free_way   = w[1:0];
      end
      if (ent_valid[idx] && !ent_pinned[idx]) begin
        if (!unpin_found || (ent_lru[idx] < min_lru)) begin
          unpin_found = 1'b1;
          victim_way  = w[1:0];
          min_lru     = ent_lru[idx];
        end
      end
    end
  end

  logic [5:0] hit_flat_idx;
  logic [5:0] free_flat_idx;
  logic [5:0] victim_flat_idx;
  assign hit_flat_idx    = {req_set, hit_way};
  assign free_flat_idx   = {req_set, free_way};
  assign victim_flat_idx = {req_set, victim_way};

  logic eff_pin;
  assign eff_pin = req_pin_i || (req_attn_mode_i == kv_pkg::ATTN_HYBRID_LIN);

  integer k;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state             <= S_IDLE;
      lru_clock         <= 16'd1;
      sweep_idx         <= 6'd0;
      sweep_cutoff      <= 16'd0;
      sweep_sink        <= 16'd0;
      sweep_reclaimed   <= 16'd0;
      rsp_valid_o       <= 1'b0;
      rsp_hit_o         <= 1'b0;
      rsp_evict_o       <= 1'b0;
      rsp_full_err_o    <= 1'b0;
      rsp_phys_id_o     <= 16'd0;
      rsp_tier_o        <= 4'd0;
      rsp_attn_mode_o   <= 4'd0;
      rsp_quant_mode_o  <= 4'd0;
      perf_hit_pulse_o  <= 1'b0;
      perf_miss_pulse_o <= 1'b0;
      for (k = 0; k < TOT_ENTRIES; k = k + 1) begin
        ent_valid[k]   <= 1'b0;
        ent_pinned[k]  <= 1'b0;
        ent_tag[k]     <= 32'd0;
        ent_tier[k]    <= 4'd0;
        ent_attn[k]    <= 4'd0;
        ent_quant[k]   <= 4'd0;
        ent_seq_pos[k] <= 16'd0;
        ent_lru[k]     <= 16'd0;
      end
    end else begin
      perf_hit_pulse_o  <= 1'b0;
      perf_miss_pulse_o <= 1'b0;

      case (state)
        S_IDLE: begin
          if (req_valid_i) begin
            case (req_cmd_i)
              2'd0: begin
                // CMD_LOOKUP
                rsp_evict_o    <= 1'b0;
                rsp_full_err_o <= 1'b0;
                if (hit_found) begin
                  ent_lru[hit_flat_idx] <= lru_clock;
                  lru_clock             <= lru_clock + 16'd1;
                  rsp_hit_o             <= 1'b1;
                  rsp_phys_id_o         <= {10'd0, hit_flat_idx};
                  rsp_tier_o            <= ent_tier[hit_flat_idx];
                  rsp_attn_mode_o       <= ent_attn[hit_flat_idx];
                  rsp_quant_mode_o      <= ent_quant[hit_flat_idx];
                  perf_hit_pulse_o      <= 1'b1;
                end else begin
                  rsp_hit_o             <= 1'b0;
                  rsp_phys_id_o         <= 16'd0;
                  rsp_tier_o            <= 4'd0;
                  rsp_attn_mode_o       <= 4'd0;
                  rsp_quant_mode_o      <= 4'd0;
                  perf_miss_pulse_o     <= 1'b1;
                end
                rsp_valid_o <= 1'b1;
                state       <= S_RSP;
              end

              2'd1: begin
                // CMD_ALLOC
                if (hit_found) begin
                  ent_tier[hit_flat_idx]    <= req_tier_i;
                  ent_attn[hit_flat_idx]    <= req_attn_mode_i;
                  ent_quant[hit_flat_idx]   <= req_quant_mode_i;
                  ent_seq_pos[hit_flat_idx] <= req_seq_pos_i;
                  ent_pinned[hit_flat_idx]  <= eff_pin;
                  ent_lru[hit_flat_idx]     <= lru_clock;
                  lru_clock                 <= lru_clock + 16'd1;
                  rsp_hit_o                 <= 1'b1;
                  rsp_evict_o               <= 1'b0;
                  rsp_full_err_o            <= 1'b0;
                  rsp_phys_id_o             <= {10'd0, hit_flat_idx};
                  rsp_tier_o                <= req_tier_i;
                  rsp_attn_mode_o           <= req_attn_mode_i;
                  rsp_quant_mode_o          <= req_quant_mode_i;
                end else if (free_found) begin
                  ent_valid[free_flat_idx]   <= 1'b1;
                  ent_tag[free_flat_idx]     <= req_key_i;
                  ent_tier[free_flat_idx]    <= req_tier_i;
                  ent_attn[free_flat_idx]    <= req_attn_mode_i;
                  ent_quant[free_flat_idx]   <= req_quant_mode_i;
                  ent_seq_pos[free_flat_idx] <= req_seq_pos_i;
                  ent_pinned[free_flat_idx]  <= eff_pin;
                  ent_lru[free_flat_idx]     <= lru_clock;
                  lru_clock                  <= lru_clock + 16'd1;
                  rsp_hit_o                  <= 1'b0;
                  rsp_evict_o                <= 1'b0;
                  rsp_full_err_o             <= 1'b0;
                  rsp_phys_id_o              <= {10'd0, free_flat_idx};
                  rsp_tier_o                 <= req_tier_i;
                  rsp_attn_mode_o            <= req_attn_mode_i;
                  rsp_quant_mode_o           <= req_quant_mode_i;
                end else if (unpin_found) begin
                  ent_valid[victim_flat_idx]   <= 1'b1;
                  ent_tag[victim_flat_idx]     <= req_key_i;
                  ent_tier[victim_flat_idx]    <= req_tier_i;
                  ent_attn[victim_flat_idx]    <= req_attn_mode_i;
                  ent_quant[victim_flat_idx]   <= req_quant_mode_i;
                  ent_seq_pos[victim_flat_idx] <= req_seq_pos_i;
                  ent_pinned[victim_flat_idx]  <= eff_pin;
                  ent_lru[victim_flat_idx]     <= lru_clock;
                  lru_clock                    <= lru_clock + 16'd1;
                  rsp_hit_o                    <= 1'b0;
                  rsp_evict_o                  <= 1'b1;
                  rsp_full_err_o               <= 1'b0;
                  rsp_phys_id_o                <= {10'd0, victim_flat_idx};
                  rsp_tier_o                   <= req_tier_i;
                  rsp_attn_mode_o              <= req_attn_mode_i;
                  rsp_quant_mode_o             <= req_quant_mode_i;
                end else begin
                  rsp_hit_o      <= 1'b0;
                  rsp_evict_o    <= 1'b0;
                  rsp_full_err_o <= 1'b1;
                  rsp_phys_id_o  <= 16'd0;
                  rsp_tier_o     <= 4'd0;
                end
                rsp_valid_o <= 1'b1;
                state       <= S_RSP;
              end

              2'd2: begin
                // CMD_MIGRATE: update tier_loc in place
                rsp_evict_o    <= 1'b0;
                rsp_full_err_o <= 1'b0;
                if (hit_found) begin
                  ent_tier[hit_flat_idx] <= req_tier_i;
                  ent_lru[hit_flat_idx]  <= lru_clock;
                  lru_clock              <= lru_clock + 16'd1;
                  rsp_hit_o              <= 1'b1;
                  rsp_phys_id_o          <= {10'd0, hit_flat_idx};
                  rsp_tier_o             <= req_tier_i;
                  rsp_attn_mode_o        <= ent_attn[hit_flat_idx];
                  rsp_quant_mode_o       <= ent_quant[hit_flat_idx];
                end else begin
                  rsp_hit_o              <= 1'b0;
                  rsp_phys_id_o          <= 16'd0;
                  rsp_tier_o             <= 4'd0;
                end
                rsp_valid_o <= 1'b1;
                state       <= S_RSP;
              end

              2'd3: begin
                // CMD_SWA_EVICT: start sweep over all 64 entries
                sweep_idx       <= 6'd0;
                sweep_sink      <= swa_sink_blocks_i;
                sweep_cutoff    <= (req_seq_pos_i > swa_window_blocks_i)
                                   ? (req_seq_pos_i - swa_window_blocks_i)
                                   : 16'd0;
                sweep_reclaimed <= 16'd0;
                state           <= S_SWA_SWEEP;
              end
            endcase
          end
        end

        S_SWA_SWEEP: begin
          if (ent_valid[sweep_idx] &&
              (ent_attn[sweep_idx] == kv_pkg::ATTN_SWA_SINK) &&
              !ent_pinned[sweep_idx] &&
              (ent_seq_pos[sweep_idx] >= sweep_sink) &&
              (ent_seq_pos[sweep_idx] < sweep_cutoff)) begin
            ent_valid[sweep_idx] <= 1'b0;
            sweep_reclaimed      <= sweep_reclaimed + 16'd1;
          end

          if (sweep_idx == 6'd63) begin
            rsp_valid_o      <= 1'b1;
            rsp_hit_o        <= 1'b1;
            rsp_evict_o      <= 1'b0;
            rsp_full_err_o   <= 1'b0;
            rsp_phys_id_o    <= (ent_valid[sweep_idx] &&
                                 (ent_attn[sweep_idx] == kv_pkg::ATTN_SWA_SINK) &&
                                 !ent_pinned[sweep_idx] &&
                                 (ent_seq_pos[sweep_idx] >= sweep_sink) &&
                                 (ent_seq_pos[sweep_idx] < sweep_cutoff))
                                ? (sweep_reclaimed + 16'd1)
                                : sweep_reclaimed;
            rsp_tier_o       <= 4'd0;
            rsp_attn_mode_o  <= kv_pkg::ATTN_SWA_SINK;
            rsp_quant_mode_o <= 4'd0;
            state            <= S_RSP;
          end else begin
            sweep_idx <= sweep_idx + 6'd1;
          end
        end

        S_RSP: begin
          if (rsp_valid_o && rsp_ready_i) begin
            rsp_valid_o <= 1'b0;
            state       <= S_IDLE;
          end
        end

        default: state <= S_IDLE;
      endcase
    end
  end
endmodule
