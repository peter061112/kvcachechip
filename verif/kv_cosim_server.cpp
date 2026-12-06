// Live Verilator RTL Co-Simulation RPC Server for KVC-1000 Python Driver & Connector
// Line-oriented stdin/stdout protocol allowing sw/driver.py (VerilatorBackend) to
// execute real MMIO CSRs and 128-bit KV descriptors directly on synthesized kv_chip_top!
//
// Commands:
//   RESET                               -> OK
//   CSR_RD <hex_addr>                   -> OK <hex32>
//   CSR_WR <hex_addr> <hex_val>         -> OK
//   EXEC <w0> <w1> <w2> <w3> <n_in> [lo0 hi0 ...]
//                                       -> OK <tag> <status> <flags> <result> <n_out> [lo0 hi0 ...]
//   QUIT                                -> OK

#include <cstdint>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "vip/kv_tier_vips.hpp"

using namespace kvc;

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  ChipSimHarness sim;

  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    std::istringstream iss(line);
    std::string cmd;
    iss >> cmd;
    try {
      if (cmd == "RESET") {
        sim.reset();
        std::cout << "OK\n" << std::flush;
      } else if (cmd == "CSR_RD") {
        std::string sa;
        iss >> sa;
        uint16_t addr = uint16_t(std::stoul(sa, nullptr, 16));
        uint32_t val = sim.csr_read(addr);
        std::cout << "OK " << std::hex << std::setw(8) << std::setfill('0') << val
                  << std::dec << "\n" << std::flush;
      } else if (cmd == "CSR_WR") {
        std::string sa, sv;
        iss >> sa >> sv;
        uint16_t addr = uint16_t(std::stoul(sa, nullptr, 16));
        uint32_t val = uint32_t(std::stoul(sv, nullptr, 16));
        sim.csr_write(addr, val);
        std::cout << "OK\n" << std::flush;
      } else if (cmd == "EXEC") {
        std::string sw0, sw1, sw2, sw3;
        size_t n_in = 0;
        iss >> sw0 >> sw1 >> sw2 >> sw3 >> n_in;
        Desc128 d;
        d.w0 = uint32_t(std::stoul(sw0, nullptr, 16));
        d.w1 = uint32_t(std::stoul(sw1, nullptr, 16));
        d.w2 = uint32_t(std::stoul(sw2, nullptr, 16));
        d.w3 = uint32_t(std::stoul(sw3, nullptr, 16));
        std::vector<Beat128> in_beats(n_in);
        for (size_t i = 0; i < n_in; ++i) {
          std::string slo, shi;
          iss >> slo >> shi;
          in_beats[i].lo = std::stoull(slo, nullptr, 16);
          in_beats[i].hi = std::stoull(shi, nullptr, 16);
        }
        std::vector<Beat128> out_beats;
        Completion c = sim.exec_cmd(d, in_beats, out_beats);
        std::cout << "OK " << std::hex << c.tag << " " << int(c.status) << " "
                  << int(c.flags) << " " << std::setw(8) << std::setfill('0')
                  << c.result_val << std::dec << " " << out_beats.size();
        for (const auto& b : out_beats) {
          std::cout << " " << std::hex << std::setw(16) << std::setfill('0')
                    << b.lo << " " << std::setw(16) << std::setfill('0') << b.hi;
        }
        std::cout << std::dec << "\n" << std::flush;
      } else if (cmd == "QUIT") {
        std::cout << "OK\n" << std::flush;
        break;
      } else {
        std::cout << "ERR unknown_cmd\n" << std::flush;
      }
    } catch (const std::exception& ex) {
      std::cout << "ERR " << ex.what() << "\n" << std::flush;
    }
  }
  return 0;
}
