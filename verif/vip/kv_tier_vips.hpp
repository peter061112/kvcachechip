// Cycle-accurate Behavioral VIPs for KVC-1000 External Ports
// Models DDR5+ECC (72-bit), RoCEv2 RDMA NIC (64-bit), and NVMe-oF Storage Target (64-bit)
// with configurable latency pipelines and randomized backpressure stalls.

#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "Vkv_chip_top.h"
#include "verilated.h"

namespace kvc {

// Canonical ABI constants (matching rtl/kv_pkg.sv & sw/abi.py)
constexpr uint32_t CHIP_ID_VAL = 0x4B561000u;
constexpr uint32_t VERSION_VAL = 0x00010200u;

constexpr uint8_t ATTN_GQA = 0;
constexpr uint8_t ATTN_MLA = 1;
constexpr uint8_t ATTN_SWA_SINK = 2;
constexpr uint8_t ATTN_HYBRID_LIN = 3;
constexpr uint8_t ATTN_SPARSE = 4;

constexpr uint8_t Q_BYPASS = 0;
constexpr uint8_t Q_FP8_E4M3 = 1;
constexpr uint8_t Q_INT8 = 2;
constexpr uint8_t Q_INT4_GRP = 3;

constexpr uint8_t TIER_HOST = 0;
constexpr uint8_t TIER_SRAM = 1;
constexpr uint8_t TIER_DDR5 = 2;
constexpr uint8_t TIER_RDMA = 3;
constexpr uint8_t TIER_NVMEOF = 4;

constexpr uint8_t OP_KV_PUT = 0x01;
constexpr uint8_t OP_KV_GET = 0x02;
constexpr uint8_t OP_PREFIX_LOOKUP = 0x03;
constexpr uint8_t OP_TIER_MIGRATE = 0x04;
constexpr uint8_t OP_NDP_TOPK_SCORE = 0x05;
constexpr uint8_t OP_NDP_MLA_REPACK = 0x06;
constexpr uint8_t OP_SWA_EVICT = 0x07;
constexpr uint8_t OP_NOP_FENCE = 0x08;

constexpr uint8_t ST_OK = 0x00;
constexpr uint8_t ST_MISS = 0x01;
constexpr uint8_t ST_INVALID_OP = 0x02;
constexpr uint8_t ST_ECC_UE = 0x03;
constexpr uint8_t ST_TIER_FULL = 0x05;

constexpr uint16_t REG_CHIP_ID = 0x000;
constexpr uint16_t REG_VERSION = 0x004;
constexpr uint16_t REG_CTRL = 0x008;
constexpr uint16_t REG_STATUS = 0x00C;
constexpr uint16_t REG_SQ_PUSH_W0 = 0x010;
constexpr uint16_t REG_SQ_PUSH_W1 = 0x014;
constexpr uint16_t REG_SQ_PUSH_W2 = 0x018;
constexpr uint16_t REG_SQ_PUSH_W3 = 0x01C;
constexpr uint16_t REG_CQ_POP_W0 = 0x020;
constexpr uint16_t REG_CQ_POP_W1 = 0x024;
constexpr uint16_t REG_SQ_CQ_DEPTH = 0x028;
constexpr uint16_t REG_FAULT_INJ = 0x030;
constexpr uint16_t REG_SWA_CFG = 0x034;
constexpr uint16_t REG_NDP_CFG = 0x038;
constexpr uint16_t REG_PERF_CMDS = 0x040;
constexpr uint16_t REG_PERF_PREFIX_HITS = 0x044;
constexpr uint16_t REG_PERF_PREFIX_MISS = 0x048;
constexpr uint16_t REG_PERF_UCIE_RETRIES = 0x04C;
constexpr uint16_t REG_PERF_ECC_CE = 0x050;
constexpr uint16_t REG_PERF_ECC_UE = 0x054;
constexpr uint16_t REG_PERF_BYTES_XFER = 0x058;
constexpr uint16_t REG_PERF_CYCLES = 0x05C;
constexpr uint16_t REG_IRQ_STATUS = 0x060;

struct Beat128 {
  uint64_t lo = 0;
  uint64_t hi = 0;
  bool operator==(const Beat128& o) const { return lo == o.lo && hi == o.hi; }
  bool operator!=(const Beat128& o) const { return !(*this == o); }
};

struct Word72 {
  uint64_t lo = 0;  // bits [63:0]
  uint8_t hi = 0;   // bits [71:64]
};

struct Completion {
  uint16_t tag = 0;
  uint8_t status = 0;
  uint8_t flags = 0;
  uint32_t result_val = 0;
};

struct Desc128 {
  uint32_t w0 = 0;
  uint32_t w1 = 0;
  uint32_t w2 = 0;
  uint32_t w3 = 0;
};

inline Desc128 make_desc(
    uint8_t opcode,
    uint8_t attn_mode,
    uint8_t quant_mode,
    uint8_t src_tier,
    uint8_t dst_tier,
    uint8_t flags,
    uint16_t tag,
    uint16_t len_beats,
    uint32_t key,
    uint16_t seq_pos = 0,
    uint16_t remote_meta = 0) {
  Desc128 d;
  d.w0 = uint32_t(opcode) | (uint32_t(attn_mode & 0xF) << 8) |
         (uint32_t(quant_mode & 0xF) << 12) | (uint32_t(src_tier & 0xF) << 16) |
         (uint32_t(dst_tier & 0xF) << 20) | (uint32_t(flags) << 24);
  d.w1 = uint32_t(tag) | (uint32_t(len_beats) << 16);
  d.w2 = key;
  d.w3 = uint32_t(seq_pos) | (uint32_t(remote_meta) << 16);
  return d;
}

class Tier64Vip {
 public:
  explicit Tier64Vip(int read_lat_cycles, uint32_t seed)
      : lat_(read_lat_cycles), rng_(seed) {}

  void set_stall_pct(int pct) { stall_pct_ = pct; }

  void pre_edge(bool req_valid, bool req_we, uint16_t addr, uint64_t wdata,
                uint8_t& ready_sig) {
    bool ready = (stall_pct_ == 0) || (int(rng_() % 100) >= stall_pct_);
    ready_sig = ready ? 1 : 0;
    if (req_valid && ready) {
      if (req_we) {
        mem_[addr] = wdata;
        writes_++;
      } else {
        uint64_t val = mem_.count(addr) ? mem_[addr] : 0ULL;
        pending_.push_back({cycle_ + lat_, val});
        reads_++;
      }
    }
  }

  void post_edge(uint8_t& rsp_valid, uint64_t& rsp_rdata) {
    cycle_++;
    if (!pending_.empty() && pending_.front().ready_cycle <= cycle_) {
      rsp_valid = 1;
      rsp_rdata = pending_.front().val;
      pending_.pop_front();
    } else {
      rsp_valid = 0;
      rsp_rdata = 0;
    }
  }

  uint64_t reads() const { return reads_; }
  uint64_t writes() const { return writes_; }
  void reset() {
    mem_.clear();
    pending_.clear();
    cycle_ = 0;
    reads_ = 0;
    writes_ = 0;
  }

 private:
  struct PendingRd {
    uint64_t ready_cycle;
    uint64_t val;
  };
  int lat_;
  int stall_pct_ = 0;
  std::mt19937 rng_;
  uint64_t cycle_ = 0;
  uint64_t reads_ = 0;
  uint64_t writes_ = 0;
  std::unordered_map<uint16_t, uint64_t> mem_;
  std::deque<PendingRd> pending_;
};

class Ddr72Vip {
 public:
  explicit Ddr72Vip(int read_lat_cycles, uint32_t seed)
      : lat_(read_lat_cycles), rng_(seed) {}

  void set_stall_pct(int pct) { stall_pct_ = pct; }

  void pre_edge(bool req_valid, bool req_we, uint16_t addr,
                const VlWide<3>& wdata, uint8_t& ready_sig) {
    bool ready = (stall_pct_ == 0) || (int(rng_() % 100) >= stall_pct_);
    ready_sig = ready ? 1 : 0;
    if (req_valid && ready) {
      Word72 w;
      w.lo = uint64_t(wdata[0]) | (uint64_t(wdata[1]) << 32);
      w.hi = uint8_t(wdata[2] & 0xFF);
      if (req_we) {
        mem_[addr] = w;
        writes_++;
      } else {
        Word72 val = mem_.count(addr) ? mem_[addr] : Word72{};
        pending_.push_back({cycle_ + lat_, val});
        reads_++;
      }
    }
  }

  void post_edge(uint8_t& rsp_valid, VlWide<3>& rsp_rdata) {
    cycle_++;
    if (!pending_.empty() && pending_.front().ready_cycle <= cycle_) {
      rsp_valid = 1;
      Word72 w = pending_.front().val;
      rsp_rdata[0] = uint32_t(w.lo & 0xFFFFFFFFULL);
      rsp_rdata[1] = uint32_t((w.lo >> 32) & 0xFFFFFFFFULL);
      rsp_rdata[2] = uint32_t(w.hi);
      pending_.pop_front();
    } else {
      rsp_valid = 0;
      rsp_rdata[0] = 0;
      rsp_rdata[1] = 0;
      rsp_rdata[2] = 0;
    }
  }

  uint64_t reads() const { return reads_; }
  uint64_t writes() const { return writes_; }
  void reset() {
    mem_.clear();
    pending_.clear();
    cycle_ = 0;
    reads_ = 0;
    writes_ = 0;
  }

 private:
  struct PendingRd {
    uint64_t ready_cycle;
    Word72 val;
  };
  int lat_;
  int stall_pct_ = 0;
  std::mt19937 rng_;
  uint64_t cycle_ = 0;
  uint64_t reads_ = 0;
  uint64_t writes_ = 0;
  std::unordered_map<uint16_t, Word72> mem_;
  std::deque<PendingRd> pending_;
};

class ChipSimHarness {
 public:
  ChipSimHarness()
      : ddr_(3, 101), rdma_(7, 202), nvme_(12, 303), rng_(404) {
    dut_.clk = 0;
    dut_.rst_n = 0;
    dut_.csr_wr_i = 0;
    dut_.csr_rd_i = 0;
    dut_.csr_addr_i = 0;
    dut_.csr_wdata_i = 0;
    dut_.host_in_valid_i = 0;
    dut_.host_out_ready_i = 1;
    dut_.ddr_req_ready_i = 1;
    dut_.ddr_rsp_valid_i = 0;
    dut_.rdma_req_ready_i = 1;
    dut_.rdma_rsp_valid_i = 0;
    dut_.nvme_req_ready_i = 1;
    dut_.nvme_rsp_valid_i = 0;
    reset();
  }

  void set_stress_stalls(int tier_stall_pct, int host_out_stall_pct) {
    ddr_.set_stall_pct(tier_stall_pct);
    rdma_.set_stall_pct(tier_stall_pct);
    nvme_.set_stall_pct(tier_stall_pct);
    host_out_stall_pct_ = host_out_stall_pct;
  }

  void reset() {
    ddr_.reset();
    rdma_.reset();
    nvme_.reset();
    dut_.rst_n = 0;
    for (int i = 0; i < 6; ++i) tick();
    dut_.rst_n = 1;
    for (int i = 0; i < 3; ++i) tick();
  }

  void tick() {
    // Evaluate combinational outputs before rising edge
    dut_.eval();

    // VIPs sample request lines before posedge
    ddr_.pre_edge(dut_.ddr_req_valid_o, dut_.ddr_req_we_o, dut_.ddr_req_addr_o,
                  dut_.ddr_req_wdata_o, dut_.ddr_req_ready_i);
    rdma_.pre_edge(dut_.rdma_req_valid_o, dut_.rdma_req_we_o,
                   dut_.rdma_req_addr_o, dut_.rdma_req_wdata_o,
                   dut_.rdma_req_ready_i);
    nvme_.pre_edge(dut_.nvme_req_valid_o, dut_.nvme_req_we_o,
                   dut_.nvme_req_addr_o, dut_.nvme_req_wdata_o,
                   dut_.nvme_req_ready_i);
    dut_.eval();

    // Rising edge
    dut_.clk = 1;
    dut_.eval();

    // Update VIP responses for next cycle
    ddr_.post_edge(dut_.ddr_rsp_valid_i, dut_.ddr_rsp_rdata_i);
    rdma_.post_edge(dut_.rdma_rsp_valid_i, dut_.rdma_rsp_rdata_i);
    nvme_.post_edge(dut_.nvme_rsp_valid_i, dut_.nvme_rsp_rdata_i);

    // Falling edge
    dut_.clk = 0;
    dut_.eval();
    total_cycles_++;
  }

  void csr_write(uint16_t addr, uint32_t val) {
    dut_.csr_wr_i = 1;
    dut_.csr_rd_i = 0;
    dut_.csr_addr_i = addr;
    dut_.csr_wdata_i = val;
    tick();
    dut_.csr_wr_i = 0;
    dut_.eval();
  }

  uint32_t csr_read(uint16_t addr) {
    dut_.csr_wr_i = 0;
    dut_.csr_rd_i = 1;
    dut_.csr_addr_i = addr;
    dut_.eval();
    uint32_t v = dut_.csr_rdata_o;
    tick();
    dut_.csr_rd_i = 0;
    dut_.eval();
    return v;
  }

  void push_desc(const Desc128& d) {
    csr_write(REG_SQ_PUSH_W0, d.w0);
    csr_write(REG_SQ_PUSH_W1, d.w1);
    csr_write(REG_SQ_PUSH_W2, d.w2);
    csr_write(REG_SQ_PUSH_W3, d.w3);
  }

  // Execute a descriptor along with optional host input beats & captured host output beats
  Completion exec_cmd(const Desc128& d, const std::vector<Beat128>& in_beats,
                      std::vector<Beat128>& out_beats,
                      int max_cycles = 20000) {
    out_beats.clear();
    push_desc(d);

    size_t in_idx = 0;
    int cycles = 0;
    while (cycles < max_cycles) {
      // Drive host ingress if beats remain
      if (in_idx < in_beats.size()) {
        dut_.host_in_valid_i = 1;
        dut_.host_in_data_i[0] = uint32_t(in_beats[in_idx].lo & 0xFFFFFFFFULL);
        dut_.host_in_data_i[1] = uint32_t((in_beats[in_idx].lo >> 32) & 0xFFFFFFFFULL);
        dut_.host_in_data_i[2] = uint32_t(in_beats[in_idx].hi & 0xFFFFFFFFULL);
        dut_.host_in_data_i[3] = uint32_t((in_beats[in_idx].hi >> 32) & 0xFFFFFFFFULL);
      } else {
        dut_.host_in_valid_i = 0;
      }

      // Drive host egress ready (with optional randomized backpressure)
      bool out_rdy = (host_out_stall_pct_ == 0) ||
                     (int(rng_() % 100) >= host_out_stall_pct_);
      dut_.host_out_ready_i = out_rdy ? 1 : 0;

      dut_.eval();
      bool in_fire = (in_idx < in_beats.size()) && (dut_.host_in_ready_o != 0);
      bool out_fire = (dut_.host_out_valid_o != 0) && out_rdy;
      Beat128 captured;
      if (out_fire) {
        captured.lo = uint64_t(dut_.host_out_data_o[0]) |
                      (uint64_t(dut_.host_out_data_o[1]) << 32);
        captured.hi = uint64_t(dut_.host_out_data_o[2]) |
                      (uint64_t(dut_.host_out_data_o[3]) << 32);
      }

      tick();
      if (in_fire) in_idx++;
      if (out_fire) out_beats.push_back(captured);

      // Check CQ depth (only complete once all egress flits drained from UCIe bridge!)
      uint32_t depth = csr_read_comb(REG_SQ_CQ_DEPTH);
      uint16_t cq_cnt = uint16_t((depth >> 16) & 0xFFFF);
      if (cq_cnt > 0 && in_idx == in_beats.size() && dut_.host_out_valid_o == 0) {
        // Give UCIe main->io bridge 8 drain ticks in case final flit is in flight on D2D wire
        bool drained = false;
        for (int dr = 0; dr < 24; ++dr) {
          dut_.host_in_valid_i = 0;
          dut_.host_out_ready_i = 1;
          dut_.eval();
          if (dut_.host_out_valid_o) {
            Beat128 b;
            b.lo = uint64_t(dut_.host_out_data_o[0]) |
                   (uint64_t(dut_.host_out_data_o[1]) << 32);
            b.hi = uint64_t(dut_.host_out_data_o[2]) |
                   (uint64_t(dut_.host_out_data_o[3]) << 32);
            out_beats.push_back(b);
            dr = 0;  // reset drain counter while data is still arriving
          }
          tick();
          if (dr >= 6 && !dut_.host_out_valid_o) {
            drained = true;
            break;
          }
        }
        (void)drained;
        uint32_t w0 = csr_read(REG_CQ_POP_W0);
        uint32_t w1 = csr_read(REG_CQ_POP_W1);
        Completion c;
        c.tag = uint16_t(w0 & 0xFFFF);
        c.status = uint8_t((w0 >> 16) & 0xFF);
        c.flags = uint8_t((w0 >> 24) & 0xFF);
        c.result_val = w1;
        dut_.host_in_valid_i = 0;
        dut_.host_out_ready_i = 1;
        return c;
      }
      cycles++;
    }
    throw std::runtime_error("DEADLOCK/TIMEOUT waiting for KVC-1000 completion!");
  }

  uint32_t csr_read_comb(uint16_t addr) {
    dut_.csr_wr_i = 0;
    dut_.csr_rd_i = 0;
    dut_.csr_addr_i = addr;
    dut_.eval();
    return dut_.csr_rdata_o;
  }

  uint64_t total_cycles() const { return total_cycles_; }
  Vkv_chip_top& dut() { return dut_; }
  const Ddr72Vip& ddr() const { return ddr_; }
  const Tier64Vip& rdma() const { return rdma_; }
  const Tier64Vip& nvme() const { return nvme_; }

 private:
  Vkv_chip_top dut_;
  Ddr72Vip ddr_;
  Tier64Vip rdma_;
  Tier64Vip nvme_;
  std::mt19937 rng_;
  int host_out_stall_pct_ = 0;
  uint64_t total_cycles_ = 0;
};

}  // namespace kvc
