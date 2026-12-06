// KVC-1000 UCIe 2.0 Die-to-Die Protocol Adapter Bridge (Synthesizable SV)
// Models full TX Die -> Silicon Bridge Wire (with Fault Injection) -> RX Die link:
//   - 128-bit flit: {vc_id[7:0], seq_num[7:0], cred_ack[15:0], payload[63:0], crc32[31:0]}
//   - Credit-based flow control preventing buffer overflow / deadlock
//   - Hardware IEEE 802.3 CRC-32 (reflected poly 0xEDB88320, matches sim/golden.py)
//   - 8-entry Replay/Retry Buffer: transparently detects CRC corruption, NACKs,
//     rewinds, and retransmits intact flits with zero payload loss!

module kv_ucie_bridge #(
  parameter int DEPTH = 8
) (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        retry_en_i,
  input  logic        fault_inj_crc_i,  // 1-cycle pulse flips bit 45 on D2D link wire
  // TX Die Ingress (source chiplet)
  input  logic        tx_valid_i,
  output logic        tx_ready_o,
  input  logic [7:0]  tx_vc_i,
  input  logic [63:0] tx_data_i,
  // RX Die Egress (destination chiplet)
  output logic        rx_valid_o,
  input  logic        rx_ready_i,
  output logic [7:0]  rx_vc_o,
  output logic [63:0] rx_data_o,
  // Link status & telemetry
  output logic        link_up_o,
  output logic        retry_pulse_o
);

  localparam int PTR_W = $clog2(DEPTH);

  // IEEE 802.3 CRC-32 over 96-bit word (12 bytes LSB-first, matches sim/golden.py)
  function automatic logic [31:0] crc32_ieee_96(input logic [95:0] w);
    logic [31:0] crc;
    logic [7:0]  b;
    int          byte_i, bit_i;
    begin
      crc = 32'hFFFF_FFFF;
      b   = 8'd0;
      for (byte_i = 0; byte_i < 12; byte_i = byte_i + 1) begin
        b   = w[8*byte_i +: 8];
        crc = crc ^ {24'd0, b};
        for (bit_i = 0; bit_i < 8; bit_i = bit_i + 1) begin
          if (crc[0]) crc = (crc >> 1) ^ 32'hEDB8_8320;
          else        crc = (crc >> 1);
        end
      end
      crc32_ieee_96 = crc ^ 32'hFFFF_FFFF;
    end
  endfunction

  assign link_up_o = rst_n;

  // -------------------------------------------------------------------------
  // TX Die Replay Buffer & Credit Tracker
  // -------------------------------------------------------------------------
  logic [7:0]  rpl_vc    [0:DEPTH-1];
  logic [7:0]  rpl_seq   [0:DEPTH-1];
  logic [63:0] rpl_data  [0:DEPTH-1];
  logic [PTR_W:0] rpl_wr_ptr;   // next slot to accept from TX ingress
  logic [PTR_W:0] rpl_send_ptr; // next slot to put on D2D wire
  logic [PTR_W:0] rpl_ack_ptr;  // oldest unacknowledged slot
  logic [7:0]     tx_seq_cnt;   // 8-bit monotonically wrapping TX sequence number

  logic [PTR_W:0] rpl_used;
  logic           rpl_has_to_send;
  assign rpl_used        = rpl_wr_ptr - rpl_ack_ptr;
  assign rpl_has_to_send = (rpl_send_ptr != rpl_wr_ptr);
  assign tx_ready_o      = (rpl_used < DEPTH[PTR_W:0]);

  // RX Die Output FIFO + Credit Tracking
  logic [7:0]     rx_fifo_vc   [0:DEPTH-1];
  logic [63:0]    rx_fifo_data [0:DEPTH-1];
  logic [PTR_W:0] rx_wr_ptr;
  logic [PTR_W:0] rx_rd_ptr;
  logic [PTR_W:0] rx_count;
  logic [7:0]     rx_expected_seq;

  assign rx_count   = rx_wr_ptr - rx_rd_ptr;
  assign rx_valid_o = (rx_count != '0);
  assign rx_vc_o    = rx_fifo_vc[rx_rd_ptr[PTR_W-1:0]];
  assign rx_data_o  = rx_fifo_data[rx_rd_ptr[PTR_W-1:0]];

  // TX credit counter = available slots in RX FIFO minus in-flight flit
  logic [PTR_W:0] tx_credits;

  // Physical D2D Silicon Bridge Pipeline Register (1-cycle wire flight)
  logic         wire_valid;
  logic [127:0] wire_flit;

  // Reverse-channel ACK / NACK + Credit Return signals from RX to TX
  logic       fb_ack_valid;
  logic       fb_nack_valid;
  logic       fb_cred_ret;

  // Pending 1-shot fault injection latch (fires on next valid wire transmission)
  logic fault_armed;

  // Combinational CRC on TX flit construction
  logic [95:0] tx_hdr_payload;
  logic [31:0] tx_crc;
  logic [PTR_W-1:0] send_slot;
  assign send_slot      = rpl_send_ptr[PTR_W-1:0];
  assign tx_hdr_payload = {rpl_vc[send_slot], rpl_seq[send_slot], 16'd0, rpl_data[send_slot]};
  assign tx_crc         = crc32_ieee_96(tx_hdr_payload);

  // Combinational CRC check on RX Die
  logic [31:0] rx_calc_crc;
  logic        rx_crc_ok;
  logic        rx_seq_ok;
  logic        rx_can_push;
  assign rx_calc_crc = crc32_ieee_96(wire_flit[127:32]);
  assign rx_crc_ok   = (rx_calc_crc == wire_flit[31:0]);
  assign rx_seq_ok   = (wire_flit[119:112] == rx_expected_seq);
  assign rx_can_push = (rx_count < DEPTH[PTR_W:0]);

  // Decide whether TX launches a flit onto the wire this cycle
  logic tx_launch;
  assign tx_launch = rpl_has_to_send && (tx_credits != '0) && !fb_nack_valid;

  // Combinational feedback from RX to TX (same-cycle D2D ACK/NACK)
  assign fb_ack_valid  = wire_valid && rx_crc_ok && rx_seq_ok && rx_can_push;
  assign fb_nack_valid = wire_valid && ((!rx_crc_ok) || (!rx_seq_ok)) && retry_en_i;
  assign fb_cred_ret   = rx_valid_o && rx_ready_i;

  integer i;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      rpl_wr_ptr      <= '0;
      rpl_send_ptr    <= '0;
      rpl_ack_ptr     <= '0;
      tx_seq_cnt      <= 8'd0;
      rx_wr_ptr       <= '0;
      rx_rd_ptr       <= '0;
      rx_expected_seq <= 8'd0;
      tx_credits      <= DEPTH[PTR_W:0];
      wire_valid      <= 1'b0;
      wire_flit       <= 128'd0;
      fault_armed     <= 1'b0;
      retry_pulse_o   <= 1'b0;
      for (i = 0; i < DEPTH; i = i + 1) begin
        rpl_vc[i]       <= 8'd0;
        rpl_seq[i]      <= 8'd0;
        rpl_data[i]     <= 64'd0;
        rx_fifo_vc[i]   <= 8'd0;
        rx_fifo_data[i] <= 64'd0;
      end
    end else begin
      retry_pulse_o <= 1'b0;

      // Latch 1-shot CRC wire fault injection until a flit actually crosses the bridge
      if (fault_inj_crc_i) begin
        fault_armed <= 1'b1;
      end

      // 1. Accept new flit into TX Replay Buffer
      if (tx_valid_i && tx_ready_o) begin
        rpl_vc[rpl_wr_ptr[PTR_W-1:0]]   <= tx_vc_i;
        rpl_seq[rpl_wr_ptr[PTR_W-1:0]]  <= tx_seq_cnt;
        rpl_data[rpl_wr_ptr[PTR_W-1:0]] <= tx_data_i;
        rpl_wr_ptr                      <= rpl_wr_ptr + {{PTR_W{1'b0}}, 1'b1};
        tx_seq_cnt                      <= tx_seq_cnt + 8'd1;
      end

      // 2. Process RX Die arrival from D2D wire
      if (fb_ack_valid) begin
        rx_fifo_vc[rx_wr_ptr[PTR_W-1:0]]   <= wire_flit[127:120];
        rx_fifo_data[rx_wr_ptr[PTR_W-1:0]] <= wire_flit[95:32];
        rx_wr_ptr                          <= rx_wr_ptr + {{PTR_W{1'b0}}, 1'b1};
        rx_expected_seq                    <= rx_expected_seq + 8'd1;
        rpl_ack_ptr                        <= rpl_ack_ptr + {{PTR_W{1'b0}}, 1'b1};
      end else if (fb_nack_valid) begin
        // Drop corrupt flit, rewind TX send pointer to oldest unacknowledged flit!
        rpl_send_ptr  <= rpl_ack_ptr;
        retry_pulse_o <= 1'b1;
      end

      // 3. Pop RX FIFO on downstream ready
      if (fb_cred_ret) begin
        rx_rd_ptr <= rx_rd_ptr + {{PTR_W{1'b0}}, 1'b1};
      end

      // 4. Launch next flit onto D2D wire (suppressed during NACK rewind cycle)
      if (fb_nack_valid) begin
        wire_valid <= 1'b0;
      end else if (tx_launch) begin
        wire_valid <= 1'b1;
        if (fault_armed) begin
          // Corrupt 1 bit on the physical bridge wire (bit 45 inside payload)
          wire_flit   <= {tx_hdr_payload, tx_crc} ^ (128'd1 << 45);
          fault_armed <= 1'b0;
        end else begin
          wire_flit   <= {tx_hdr_payload, tx_crc};
        end
        rpl_send_ptr <= rpl_send_ptr + {{PTR_W{1'b0}}, 1'b1};
      end else begin
        wire_valid <= 1'b0;
      end

      // 5. Update TX credits cleanly (consume on launch, refund on NACK drop or RX pop)
      // On NACK, the dropped flit never occupied RX FIFO, so refund 1 credit.
      case ({tx_launch, fb_cred_ret, fb_nack_valid})
        3'b100: tx_credits <= tx_credits - {{PTR_W{1'b0}}, 1'b1};
        3'b010: tx_credits <= tx_credits + {{PTR_W{1'b0}}, 1'b1};
        3'b001: tx_credits <= tx_credits + {{PTR_W{1'b0}}, 1'b1};
        3'b011: tx_credits <= tx_credits + {{(PTR_W-1){1'b0}}, 2'd2};
        3'b111: tx_credits <= tx_credits + {{PTR_W{1'b0}}, 1'b1};
        default: tx_credits <= tx_credits;
      endcase
    end
  end
endmodule
