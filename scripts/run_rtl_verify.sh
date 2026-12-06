#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

mkdir -p build reports verif/vectors

RTL_SRCS=(
  rtl/kv_pkg.sv
  rtl/kv_ecc_secded.sv
  rtl/kv_quant_engine.sv
  rtl/kv_radix_mmu.sv
  rtl/kv_ndp_engine.sv
  rtl/kv_ucie_bridge.sv
  rtl/kv_csr_cmdq.sv
  rtl/kv_tiered_dma.sv
  rtl/kv_chip_top.sv
)

echo "[1/4] Verilator strict lint (--lint-only -Wall)..."
verilator --lint-only -Wall "${RTL_SRCS[@]}" --top-module kv_chip_top
echo "      Lint passed with 0 warnings."

echo "[2/4] Generating bit-exact golden vectors from sim/golden.py..."
python3 verif/gen_golden_vectors.py

echo "[3/4] Compiling Verilator simulation testbench (build/tb_kv_chip_top)..."
verilator --cc --exe --build -j "$(nproc)" -Wall \
  --Mdir build/obj_tb \
  -CFLAGS "-std=c++17 -O2 -I${ROOT_DIR}/verif" \
  -o "${ROOT_DIR}/build/tb_kv_chip_top" \
  "${RTL_SRCS[@]}" \
  "${ROOT_DIR}/verif/tb_kv_chip_top.cpp" \
  --top-module kv_chip_top

echo "[4/4] Compiling live Verilator Co-Sim RPC server (build/kv_cosim_server)..."
verilator --cc --exe --build -j "$(nproc)" -Wall \
  --Mdir build/obj_cosim \
  -CFLAGS "-std=c++17 -O2 -I${ROOT_DIR}/verif" \
  -o "${ROOT_DIR}/build/kv_cosim_server" \
  "${RTL_SRCS[@]}" \
  "${ROOT_DIR}/verif/kv_cosim_server.cpp" \
  --top-module kv_chip_top

echo "[RUN] Executing 8-suite KVC-1000 RTL verification..."
"${ROOT_DIR}/build/tb_kv_chip_top" \
  "${ROOT_DIR}/verif/vectors/golden_vectors.txt" \
  "${ROOT_DIR}/reports/rtl_verify_report.json"
