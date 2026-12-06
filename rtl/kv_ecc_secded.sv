// KVC-1000 Hamming (72,64) SECDED ECC Codec (Simultaneous Encode + Decode)
// Bit-exact match to sim/golden.py::ecc_secded_encode / ecc_secded_decode.
// Codeword layout: {overall_parity[71], hamming_parity[70:64], data[63:0]}

module kv_ecc_secded (
  // Encoder port
  input  logic [63:0] enc_data_i,
  output logic [71:0] enc_code_o,
  // Decoder port
  input  logic [71:0] dec_code_i,
  output logic [63:0] dec_data_o,
  output logic        dec_ce_o,  // Single-bit corrected error
  output logic        dec_ue_o   // Double-bit uncorrectable error
);
  // Precomputed Hamming masks matching _DATA_POSITIONS in sim/golden.py
  localparam logic [63:0] P0_MASK = 64'hAB55_5555_56AA_AD5B;
  localparam logic [63:0] P1_MASK = 64'hCD99_9999_9B33_366D;
  localparam logic [63:0] P2_MASK = 64'hF1E1_E1E1_E3C3_C78E;
  localparam logic [63:0] P3_MASK = 64'h01FE_01FE_03FC_07F0;
  localparam logic [63:0] P4_MASK = 64'h01FF_FE00_03FF_F800;
  localparam logic [63:0] P5_MASK = 64'h01FF_FFFF_FC00_0000;
  localparam logic [63:0] P6_MASK = 64'hFE00_0000_0000_0000;

  logic [6:0]  enc_p;
  logic        enc_overall;

  logic [63:0] raw_data;
  logic [6:0]  p_rx;
  logic        overall_rx;
  logic [6:0]  syndrome;
  logic        overall_err;
  logic [63:0] flip_mask;

  always_comb begin
    // Encode path
    enc_p[0]    = ^(enc_data_i & P0_MASK);
    enc_p[1]    = ^(enc_data_i & P1_MASK);
    enc_p[2]    = ^(enc_data_i & P2_MASK);
    enc_p[3]    = ^(enc_data_i & P3_MASK);
    enc_p[4]    = ^(enc_data_i & P4_MASK);
    enc_p[5]    = ^(enc_data_i & P5_MASK);
    enc_p[6]    = ^(enc_data_i & P6_MASK);
    enc_overall = (^enc_data_i) ^ (^enc_p);
    enc_code_o  = {enc_overall, enc_p, enc_data_i};

    // Decode path
    raw_data    = dec_code_i[63:0];
    p_rx        = dec_code_i[70:64];
    overall_rx  = dec_code_i[71];

    syndrome[0] = (^(raw_data & P0_MASK)) ^ p_rx[0];
    syndrome[1] = (^(raw_data & P1_MASK)) ^ p_rx[1];
    syndrome[2] = (^(raw_data & P2_MASK)) ^ p_rx[2];
    syndrome[3] = (^(raw_data & P3_MASK)) ^ p_rx[3];
    syndrome[4] = (^(raw_data & P4_MASK)) ^ p_rx[4];
    syndrome[5] = (^(raw_data & P5_MASK)) ^ p_rx[5];
    syndrome[6] = (^(raw_data & P6_MASK)) ^ p_rx[6];

    overall_err = (^raw_data) ^ (^p_rx) ^ overall_rx;

    flip_mask = 64'd0;
    case (syndrome)
      7'd3:  flip_mask[0]  = 1'b1;
      7'd5:  flip_mask[1]  = 1'b1;
      7'd6:  flip_mask[2]  = 1'b1;
      7'd7:  flip_mask[3]  = 1'b1;
      7'd9:  flip_mask[4]  = 1'b1;
      7'd10: flip_mask[5]  = 1'b1;
      7'd11: flip_mask[6]  = 1'b1;
      7'd12: flip_mask[7]  = 1'b1;
      7'd13: flip_mask[8]  = 1'b1;
      7'd14: flip_mask[9]  = 1'b1;
      7'd15: flip_mask[10] = 1'b1;
      7'd17: flip_mask[11] = 1'b1;
      7'd18: flip_mask[12] = 1'b1;
      7'd19: flip_mask[13] = 1'b1;
      7'd20: flip_mask[14] = 1'b1;
      7'd21: flip_mask[15] = 1'b1;
      7'd22: flip_mask[16] = 1'b1;
      7'd23: flip_mask[17] = 1'b1;
      7'd24: flip_mask[18] = 1'b1;
      7'd25: flip_mask[19] = 1'b1;
      7'd26: flip_mask[20] = 1'b1;
      7'd27: flip_mask[21] = 1'b1;
      7'd28: flip_mask[22] = 1'b1;
      7'd29: flip_mask[23] = 1'b1;
      7'd30: flip_mask[24] = 1'b1;
      7'd31: flip_mask[25] = 1'b1;
      7'd33: flip_mask[26] = 1'b1;
      7'd34: flip_mask[27] = 1'b1;
      7'd35: flip_mask[28] = 1'b1;
      7'd36: flip_mask[29] = 1'b1;
      7'd37: flip_mask[30] = 1'b1;
      7'd38: flip_mask[31] = 1'b1;
      7'd39: flip_mask[32] = 1'b1;
      7'd40: flip_mask[33] = 1'b1;
      7'd41: flip_mask[34] = 1'b1;
      7'd42: flip_mask[35] = 1'b1;
      7'd43: flip_mask[36] = 1'b1;
      7'd44: flip_mask[37] = 1'b1;
      7'd45: flip_mask[38] = 1'b1;
      7'd46: flip_mask[39] = 1'b1;
      7'd47: flip_mask[40] = 1'b1;
      7'd48: flip_mask[41] = 1'b1;
      7'd49: flip_mask[42] = 1'b1;
      7'd50: flip_mask[43] = 1'b1;
      7'd51: flip_mask[44] = 1'b1;
      7'd52: flip_mask[45] = 1'b1;
      7'd53: flip_mask[46] = 1'b1;
      7'd54: flip_mask[47] = 1'b1;
      7'd55: flip_mask[48] = 1'b1;
      7'd56: flip_mask[49] = 1'b1;
      7'd57: flip_mask[50] = 1'b1;
      7'd58: flip_mask[51] = 1'b1;
      7'd59: flip_mask[52] = 1'b1;
      7'd60: flip_mask[53] = 1'b1;
      7'd61: flip_mask[54] = 1'b1;
      7'd62: flip_mask[55] = 1'b1;
      7'd63: flip_mask[56] = 1'b1;
      7'd65: flip_mask[57] = 1'b1;
      7'd66: flip_mask[58] = 1'b1;
      7'd67: flip_mask[59] = 1'b1;
      7'd68: flip_mask[60] = 1'b1;
      7'd69: flip_mask[61] = 1'b1;
      7'd70: flip_mask[62] = 1'b1;
      7'd71: flip_mask[63] = 1'b1;
      default: flip_mask   = 64'd0;
    endcase

    dec_ce_o   = overall_err;
    dec_ue_o   = (!overall_err) && (syndrome != 7'd0);
    dec_data_o = overall_err ? (raw_data ^ flip_mask) : raw_data;
  end
endmodule
