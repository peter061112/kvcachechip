#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "================================================================"
echo " KVC-1000 Full End-to-End Acceptance Verification Gate"
echo "================================================================"

echo ""
echo ">>> [GATE 1/5] Golden Model & Simulator/PPA/TCO Pytest Suite + Benchmarks"
python3 sim/run_benchmarks.py
PYTHONPATH=. pytest -v sim/tests

echo ""
echo ">>> [GATE 2/5] Verilator -Wall Lint + Golden/Stress/Fault-Injection RTL Verification"
./scripts/run_rtl_verify.sh

echo ""
echo ">>> [GATE 3/5] Yosys Standard-Cell Synthesis & Gate/Area Estimation"
./scripts/run_yosys_synth.sh

echo ""
echo ">>> [GATE 4/5] HW/SW Driver & Framework Connector (SimBackend + Live Verilator RTL)"
PYTHONPATH=. pytest -v sw/tests

echo ""
echo ">>> [GATE 5/5] Bundle Interactive Dashboard Data & Final Gate Audit"
python3 web/build_dashboard_data.py

python3 - <<'PY'
import json
from pathlib import Path

root = Path.cwd()
checks = [
    ("sim_ppa_tco_report.json", "all_gates_passed"),
    ("rtl_verify_report.json", "all_passed"),
    ("rtl_synth_report.json", "all_passed"),
    ("sw_cosim_report.json", "all_passed"),
]
ok = True
print("\n================ FINAL ACCEPTANCE MATRIX ================")
for fname, key in checks:
    p = root / "reports" / fname
    data = json.loads(p.read_text(encoding="utf-8"))
    passed = bool(data.get(key))
    ok = ok and passed
    print(f"  [{'PASS' if passed else 'FAIL'}] reports/{fname} ({key}={passed})")
print("=========================================================")
assert (root / "web" / "index.html").exists()
assert (root / "web" / "data.js").exists()
print(f"  [PASS] web/index.html + web/data.js bundled & ready")
if not ok:
    raise SystemExit(1)
print("\nALL KVC-1000 ACCEPTANCE GATES PASSED!")
PY
