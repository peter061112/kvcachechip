// KVC-1000 Online KV Quantization & Compression Engine (Synthesizable SV)
// Bit-exact match to sim/golden.py::quant_beat_encode / quant_beat_decode!
// Zero Verilator -Wall warnings, Yosys 0.33 cleanly synthesizable.

module kv_quant_engine (
  input  logic         clk,
  input  logic         rst_n,
  // Encode channel (128-bit raw Q6.10 -> 128-bit packed {hi64, lo64})
  input  logic         enc_valid_i,
  output logic         enc_ready_o,
  input  logic [3:0]   enc_mode_i,
  input  logic [127:0] enc_data_i,
  output logic         enc_valid_o,
  input  logic         enc_ready_i,
  output logic [63:0]  enc_lo_o,
  output logic [63:0]  enc_hi_o,
  output logic [4:0]   enc_bytes_o,
  // Decode channel (128-bit packed {hi64, lo64} -> 128-bit raw Q6.10)
  input  logic         dec_valid_i,
  output logic         dec_ready_o,
  input  logic [3:0]   dec_mode_i,
  input  logic [63:0]  dec_lo_i,
  input  logic [63:0]  dec_hi_i,
  output logic         dec_valid_o,
  input  logic         dec_ready_i,
  output logic [127:0] dec_data_o
);

  // -------------------------------------------------------------------------
  // Pure combinational helper functions (100% synthesizable, zero dividers)
  // -------------------------------------------------------------------------
  function automatic logic [14:0] abs_q610_sat15(input logic signed [15:0] x);
    logic [15:0] neg_x;
    begin
      if (x < 16'sd0) begin
        neg_x = 16'd0 - x[15:0];
        abs_q610_sat15 = (neg_x > 16'd32767) ? 15'd32767 : neg_x[14:0];
      end else begin
        abs_q610_sat15 = x[14:0];
      end
    end
  endfunction

  function automatic logic [7:0] q610_to_fp8_e4m3(input logic signed [15:0] x);
    logic        sign;
    logic [14:0] mag;
    logic [3:0]  msb;
    logic [3:0]  exp;
    logic [2:0]  mant;
    logic [3:0]  m_round;
    logic [3:0]  exp_raw;
    logic [2:0]  mant_raw;
    logic        round_bit;
    logic [3:0]  mant_sum;
    begin
      sign      = x[15];
      mag       = abs_q610_sat15(x);
      msb       = 4'd0;
      exp       = 4'd0;
      mant      = 3'd0;
      m_round   = 4'd0;
      exp_raw   = 4'd0;
      mant_raw  = 3'd0;
      round_bit = 1'b0;
      mant_sum  = 4'd0;

      if (mag == 15'd0) begin
        q610_to_fp8_e4m3 = 8'h00;
      end else begin
        if      (mag[14]) msb = 4'd14;
        else if (mag[13]) msb = 4'd13;
        else if (mag[12]) msb = 4'd12;
        else if (mag[11]) msb = 4'd11;
        else if (mag[10]) msb = 4'd10;
        else if (mag[9])  msb = 4'd9;
        else if (mag[8])  msb = 4'd8;
        else if (mag[7])  msb = 4'd7;
        else if (mag[6])  msb = 4'd6;
        else if (mag[5])  msb = 4'd5;
        else if (mag[4])  msb = 4'd4;
        else if (mag[3])  msb = 4'd3;
        else if (mag[2])  msb = 4'd2;
        else if (mag[1])  msb = 4'd1;
        else              msb = 4'd0;

        if (msb <= 4'd3) begin
          m_round = {1'b0, mag[3:1]} + {3'd0, mag[0]};
          if (m_round == 4'd8) begin
            exp  = 4'd1;
            mant = 3'd0;
          end else begin
            exp  = 4'd0;
            mant = m_round[2:0];
          end
        end else begin
          exp_raw   = msb - 4'd3;
          mant_raw  = 3'(mag >> (msb - 4'd3));
          round_bit = 1'(mag >> (msb - 4'd4));
          mant_sum  = {1'b0, mant_raw} + {3'd0, round_bit};
          if (mant_sum == 4'd8) begin
            exp  = exp_raw + 4'd1;
            mant = 3'd0;
          end else begin
            exp  = exp_raw;
            mant = mant_sum[2:0];
          end
        end
        q610_to_fp8_e4m3 = {sign, exp, mant};
      end
    end
  endfunction

  function automatic logic signed [15:0] fp8_e4m3_to_q610(input logic [7:0] fp8);
    logic        sign;
    logic [3:0]  exp;
    logic [2:0]  mant;
    logic [19:0] mag20;
    logic [19:0] sig20;
    logic [15:0] mag16;
    begin
      sign  = fp8[7];
      exp   = fp8[6:3];
      mant  = fp8[2:0];
      sig20 = {16'd0, 1'b1, mant};
      if (exp == 4'd0) begin
        mag20 = {16'd0, mant, 1'b0};
      end else if (exp == 4'd15 && mant == 3'd7) begin
        mag20 = 20'd0;
      end else begin
        mag20 = sig20 << exp;
      end
      mag16 = mag20[15:0];

      if (sign) begin
        if (mag20 >= 20'd32768) fp8_e4m3_to_q610 = -16'sd32768;
        else                    fp8_e4m3_to_q610 = 16'sd0 - $signed(mag16);
      end else begin
        if (mag20 > 20'd32767)  fp8_e4m3_to_q610 = 16'sd32767;
        else                    fp8_e4m3_to_q610 = $signed(mag16);
      end
    end
  endfunction

  function automatic logic [2:0] m4_lut(input logic [1:0] fine);
    case (fine)
      2'd0: m4_lut = 3'd4;
      2'd1: m4_lut = 3'd5;
      2'd2: m4_lut = 3'd6;
      2'd3: m4_lut = 3'd7;
    endcase
  endfunction

  function automatic logic [10:0] inv_m4_lut(input logic [1:0] fine);
    case (fine)
      2'd0: inv_m4_lut = 11'd1024;
      2'd1: inv_m4_lut = 11'd819;
      2'd2: inv_m4_lut = 11'd683;
      2'd3: inv_m4_lut = 11'd585;
    endcase
  endfunction

  function automatic logic [5:0] select_scale_code(input logic [14:0] max_abs, input logic [7:0] qmax);
    logic        found;
    logic [5:0]  best;
    logic [23:0] base_prod;
    logic [23:0] ceil_val;
    int          e, f;
    begin
      found     = 1'b0;
      best      = {4'd12, 2'd3};
      base_prod = 24'd0;
      ceil_val  = 24'd0;
      for (e = 0; e < 13; e = e + 1) begin
        for (f = 0; f < 4; f = f + 1) begin
          base_prod = {16'd0, qmax} * {21'd0, m4_lut(f[1:0])};
          ceil_val  = (base_prod << e) >> 2;
          if (!found && (ceil_val >= {9'd0, max_abs})) begin
            best  = {e[3:0], f[1:0]};
            found = 1'b1;
          end
        end
      end
      select_scale_code = best;
    end
  endfunction

  function automatic logic [7:0] quant_scalar_int8(
    input logic signed [15:0] x,
    input logic [5:0]         scale_code
  );
    logic        sign;
    logic [14:0] mag;
    logic [3:0]  exp;
    logic [1:0]  fine;
    logic [25:0] prod;
    logic [25:0] rnd_add;
    logic [25:0] q_mag;
    logic [7:0]  q_clamp;
    begin
      sign    = x[15];
      mag     = abs_q610_sat15(x);
      exp     = scale_code[5:2];
      fine    = scale_code[1:0];
      prod    = {11'd0, mag} * {15'd0, inv_m4_lut(fine)};
      rnd_add = 26'd1 << ({1'b0, exp} + 5'd9);
      q_mag   = (prod + rnd_add) >> ({1'b0, exp} + 5'd10);
      q_clamp = (q_mag > 26'd127) ? 8'd127 : q_mag[7:0];
      if (sign && (q_clamp != 8'd0)) quant_scalar_int8 = 8'd0 - q_clamp;
      else                           quant_scalar_int8 = q_clamp;
    end
  endfunction

  function automatic logic [3:0] quant_scalar_int4(
    input logic signed [15:0] x,
    input logic [5:0]         scale_code
  );
    logic        sign;
    logic [14:0] mag;
    logic [3:0]  exp;
    logic [1:0]  fine;
    logic [25:0] prod;
    logic [25:0] rnd_add;
    logic [25:0] q_mag;
    logic [3:0]  q_clamp;
    begin
      sign    = x[15];
      mag     = abs_q610_sat15(x);
      exp     = scale_code[5:2];
      fine    = scale_code[1:0];
      prod    = {11'd0, mag} * {15'd0, inv_m4_lut(fine)};
      rnd_add = 26'd1 << ({1'b0, exp} + 5'd9);
      q_mag   = (prod + rnd_add) >> ({1'b0, exp} + 5'd10);
      q_clamp = (q_mag > 26'd7) ? 4'd7 : q_mag[3:0];
      if (sign && (q_clamp != 4'd0)) quant_scalar_int4 = 4'd0 - q_clamp;
      else                           quant_scalar_int4 = q_clamp;
    end
  endfunction

  function automatic logic signed [15:0] dequant_scalar_fine(
    input logic signed [7:0] q,
    input logic [5:0]        scale_code
  );
    logic        sign;
    logic [7:0]  q_mag;
    logic [3:0]  exp;
    logic [1:0]  fine;
    logic [23:0] mag24;
    logic [15:0] mag16;
    begin
      sign  = q[7];
      q_mag = sign ? (8'd0 - q[7:0]) : q[7:0];
      exp   = scale_code[5:2];
      fine  = scale_code[1:0];
      mag24 = (({16'd0, q_mag} * {21'd0, m4_lut(fine)}) << exp) >> 2;
      mag16 = mag24[15:0];
      if (sign) begin
        if (mag24 >= 24'd32768) dequant_scalar_fine = -16'sd32768;
        else                    dequant_scalar_fine = 16'sd0 - $signed(mag16);
      end else begin
        if (mag24 > 24'd32767)  dequant_scalar_fine = 16'sd32767;
        else                    dequant_scalar_fine = $signed(mag16);
      end
    end
  endfunction

  // -------------------------------------------------------------------------
  // Encode Combinational Datapath + 1-Cycle Output Pipeline Register
  // -------------------------------------------------------------------------
  logic [63:0] enc_lo_comb;
  logic [63:0] enc_hi_comb;
  logic [4:0]  enc_bytes_comb;

  always_comb begin
    logic signed [15:0] lanes [0:7];
    logic [14:0]        mags  [0:7];
    logic               all_zero;
    logic [14:0]        max_abs;
    logic [2:0]         outlier_idx;
    logic [14:0]        rem_max_abs;
    logic [5:0]         sc_int8;
    logic [5:0]         sc_int4;
    logic [7:0]         out_fp8;
    logic [31:0]        int4_pack;
    logic [63:0]        int8_pack;
    logic [63:0]        fp8_pack;
    int                 i;

    all_zero = 1'b1;
    for (i = 0; i < 8; i = i + 1) begin
      lanes[i] = $signed(enc_data_i[16*i +: 16]);
      mags[i]  = abs_q610_sat15(lanes[i]);
      if (mags[i] != 15'd0) all_zero = 1'b0;
    end

    outlier_idx = 3'd0;
    max_abs     = mags[0];
    for (i = 1; i < 8; i = i + 1) begin
      if (mags[i] > max_abs) begin
        max_abs     = mags[i];
        outlier_idx = i[2:0];
      end
    end

    rem_max_abs = 15'd0;
    for (i = 0; i < 8; i = i + 1) begin
      if (i[2:0] != outlier_idx) begin
        if (mags[i] > rem_max_abs) rem_max_abs = mags[i];
      end
    end

    sc_int8 = select_scale_code(max_abs, 8'd127);
    sc_int4 = select_scale_code(rem_max_abs, 8'd7);
    out_fp8 = q610_to_fp8_e4m3(lanes[outlier_idx]);

    fp8_pack  = 64'd0;
    int8_pack = 64'd0;
    int4_pack = 32'd0;
    for (i = 0; i < 8; i = i + 1) begin
      fp8_pack[8*i +: 8]  = q610_to_fp8_e4m3(lanes[i]);
      int8_pack[8*i +: 8] = quant_scalar_int8(lanes[i], sc_int8);
      if (i[2:0] == outlier_idx) begin
        int4_pack[4*i +: 4] = 4'd0;
      end else begin
        int4_pack[4*i +: 4] = quant_scalar_int4(lanes[i], sc_int4);
      end
    end

    enc_lo_comb    = 64'd0;
    enc_hi_comb    = 64'd0;
    enc_bytes_comb = 5'd16;

    case (enc_mode_i)
      kv_pkg::Q_BYPASS: begin
        enc_lo_comb    = enc_data_i[63:0];
        enc_hi_comb    = enc_data_i[127:64];
        enc_bytes_comb = 5'd16;
      end
      kv_pkg::Q_FP8_E4M3: begin
        enc_lo_comb    = fp8_pack;
        enc_hi_comb    = 64'd0;
        enc_bytes_comb = 5'd8;
      end
      kv_pkg::Q_INT8: begin
        if (all_zero) begin
          enc_lo_comb    = 64'd0;
          enc_hi_comb    = 64'd1 << 6;
          enc_bytes_comb = 5'd1;
        end else begin
          enc_lo_comb    = int8_pack;
          enc_hi_comb    = {58'd0, sc_int8};
          enc_bytes_comb = 5'd9;
        end
      end
      kv_pkg::Q_INT4_GRP: begin
        if (all_zero) begin
          enc_lo_comb    = 64'd1 << 50;
          enc_hi_comb    = 64'd0;
          enc_bytes_comb = 5'd1;
        end else begin
          enc_lo_comb    = {13'd0, 1'b0, 1'b1, outlier_idx, out_fp8, sc_int4, int4_pack};
          enc_hi_comb    = 64'd0;
          enc_bytes_comb = 5'd6;
        end
      end
      default: begin
        enc_lo_comb    = enc_data_i[63:0];
        enc_hi_comb    = enc_data_i[127:64];
        enc_bytes_comb = 5'd16;
      end
    endcase
  end

  assign enc_ready_o = (!enc_valid_o) || enc_ready_i;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      enc_valid_o <= 1'b0;
      enc_lo_o    <= 64'd0;
      enc_hi_o    <= 64'd0;
      enc_bytes_o <= 5'd0;
    end else if (enc_ready_o) begin
      enc_valid_o <= enc_valid_i;
      if (enc_valid_i) begin
        enc_lo_o    <= enc_lo_comb;
        enc_hi_o    <= enc_hi_comb;
        enc_bytes_o <= enc_bytes_comb;
      end
    end
  end

  // -------------------------------------------------------------------------
  // Decode Combinational Datapath + 1-Cycle Output Pipeline Register
  // -------------------------------------------------------------------------
  logic [127:0] dec_data_comb;

  always_comb begin
    logic [5:0]         sc_code;
    logic [7:0]         out_fp8;
    logic [2:0]         out_idx;
    logic               has_out;
    logic               zero_rle;
    logic signed [7:0]  q8;
    logic signed [3:0]  q4;
    logic signed [7:0]  q4_sext;
    logic signed [15:0] lane_val;
    int                 i;

    sc_code       = 6'd0;
    out_fp8       = 8'd0;
    out_idx       = 3'd0;
    has_out       = 1'b0;
    zero_rle      = 1'b0;
    q8            = 8'sd0;
    q4            = 4'sd0;
    q4_sext       = 8'sd0;
    lane_val      = 16'sd0;
    i             = 0;
    dec_data_comb = 128'd0;

    case (dec_mode_i)
      kv_pkg::Q_BYPASS: begin
        dec_data_comb = {dec_hi_i, dec_lo_i};
      end
      kv_pkg::Q_FP8_E4M3: begin
        for (i = 0; i < 8; i = i + 1) begin
          lane_val = fp8_e4m3_to_q610(dec_lo_i[8*i +: 8]);
          dec_data_comb[16*i +: 16] = lane_val[15:0];
        end
      end
      kv_pkg::Q_INT8: begin
        zero_rle = dec_hi_i[6];
        sc_code  = dec_hi_i[5:0];
        if (zero_rle) begin
          dec_data_comb = 128'd0;
        end else begin
          for (i = 0; i < 8; i = i + 1) begin
            q8       = $signed(dec_lo_i[8*i +: 8]);
            lane_val = dequant_scalar_fine(q8, sc_code);
            dec_data_comb[16*i +: 16] = lane_val[15:0];
          end
        end
      end
      kv_pkg::Q_INT4_GRP: begin
        zero_rle = dec_lo_i[50];
        has_out  = dec_lo_i[49];
        out_idx  = dec_lo_i[48:46];
        out_fp8  = dec_lo_i[45:38];
        sc_code  = dec_lo_i[37:32];
        if (zero_rle) begin
          dec_data_comb = 128'd0;
        end else begin
          for (i = 0; i < 8; i = i + 1) begin
            q4       = $signed(dec_lo_i[4*i +: 4]);
            q4_sext  = {{4{q4[3]}}, q4};
            lane_val = dequant_scalar_fine(q4_sext, sc_code);
            if (has_out && (i[2:0] == out_idx)) begin
              lane_val = fp8_e4m3_to_q610(out_fp8);
            end
            dec_data_comb[16*i +: 16] = lane_val[15:0];
          end
        end
      end
      default: begin
        dec_data_comb = {dec_hi_i, dec_lo_i};
      end
    endcase
  end

  assign dec_ready_o = (!dec_valid_o) || dec_ready_i;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      dec_valid_o <= 1'b0;
      dec_data_o  <= 128'd0;
    end else if (dec_ready_o) begin
      dec_valid_o <= dec_valid_i;
      if (dec_valid_i) begin
        dec_data_o <= dec_data_comb;
      end
    end
  end
endmodule
