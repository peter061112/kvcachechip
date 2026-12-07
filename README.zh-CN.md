# KVC-1000（`kvcachechip`）— 双 Chiplet 数据中心 KVCache 卸载与 L2 近存加速芯片

**KVC-1000** 是一套面向长上下文（32K–1M）与多轮 Agent 大模型推理的**双 Chiplet 数据中心 KVCache 卸载芯片**完整开源设计，涵盖硅片级架构规格书、可综合 SystemVerilog RTL 全闭环子系统、周期/事务级 PPA 与三年 TCO 仿真器、带**实时 Verilator RTL 联合仿真**的软硬件协同驱动/推理框架连接器，以及零外网依赖的交互式架构评估面板。

> [English README](README.md) ·
> [架构总览与 Trade-off](docs/01-architecture-overview.md) ·
> [双 Chiplet 封装与 UCIe 2.0 协议](docs/02-chiplet-packaging-ucie.md) ·
> [多注意力内存布局与 L2 NDP](docs/03-multi-attention-memory-spec.md) ·
> [在线量化压缩微架构](docs/04-quant-compression-microarch.md) ·
> [ISA / CSR / 协议与 RAS](docs/05-isa-csr-protocol-ras.md) ·
> [3D 封装 CAD (.stl)](cad/kvc1000_dual_chiplet_3d.stl) ·
> [2D 工程 CAD (.dxf)](cad/kvc1000_package_floorplan.dxf) ·
> [变更日志](CHANGELOG.md)

---

## 芯片渲染图与毫米级工程 CAD

<p align="center">
  <img src="docs/assets/kvc1000_chiplet_render.jpg" alt="KVC-1000 双 Chiplet 封装渲染图（TSMC N4 主 Die + TSMC N6 IO Chiplet + UCIe 2.0 2.5D 硅桥）" width="100%" />
</p>

| 数据中心 PCIe Gen6 加速卡剖视渲染（8× DDR5 + 双 400GbE OSFP） | 毫米级工程 CAD 蓝图与 2.5D 堆叠剖面图 |
| :---: | :---: |
| [![KVC-1000 加速卡渲染图](docs/assets/kvc1000_card_render.jpg)](docs/assets/kvc1000_card_render.jpg) | [![KVC-1000 CAD 工程蓝图](docs/assets/kvc1000_cad_blueprint.jpg)](docs/assets/kvc1000_cad_blueprint.jpg) |

**可下载与交互式 CAD 工程文件**（由 [`cad/generate_cad.py`](cad/generate_cad.py) 确定性参数化生成）：
- **3D 封装模型（STL）** — [`cad/kvc1000_dual_chiplet_3d.stl`](cad/kvc1000_dual_chiplet_3d.stl) *（GitHub 原生支持网页端 3D 交互旋转预览 · 45×45 mm FCBGA 基板、BGA 焊球阵列、N4 主 Die、N6 IO Chiplet、UCIe 2.0 硅桥、金属加强框与 24 颗 MLCC 电容）*
- **2D 机械封装与硅片 Floorplan（AutoCAD DXF R12）** — [`cad/kvc1000_package_floorplan.dxf`](cad/kvc1000_package_floorplan.dxf) *（毫米单位、分图层宏块 + Section A-A 堆叠剖面）*
- **矢量工程蓝图（SVG）** — [`cad/kvc1000_cad_blueprint.svg`](cad/kvc1000_cad_blueprint.svg) · **高清蓝图（JPG）** — [`docs/assets/kvc1000_cad_blueprint.jpg`](docs/assets/kvc1000_cad_blueprint.jpg)

---

## 芯片核心规格

| 子系统 | 芯片与工艺 | 关键指标 |
| --- | --- | --- |
| **主 Die** | TSMC N4（**218 mm²**，132 W typ / 160 W max） | 8 通道 DDR5-6400 + Hamming(72,64) SECDED ECC（512 GB–2 TB，**409.6 GB/s** 峰值）、64 MB 片上 SRAM、**800 Gbps** RoCEv2 RDMA NIC 卸载引擎、硬件 **NVMe-oF** Initiator/Target 卸载引擎、16 路并行 **512 GB/s** 在线量化压缩引擎（FP8-E4M3 / INT8 / INT4+Outlier / Zero-RLE）、多注意力 PagedKV Radix MMU、**L2 近存轻量注意力辅助引擎**（Top-K 稀疏块打分 + MLA `c_KV`/`k_R` 重排）、512b NoC + MMIO CSR/SQ/CQ |
| **IO Chiplet** | TSMC N6（**88 mm²**，43 W typ / 55 W max） | **UCIe 2.0** D2D 桥接对端（4×64L，**256 GB/s** 单向 / **512 GB/s** 双向，CRC-32 + 信用流控 + Replay）、PCIe Gen6 x16 + CXL 3.1（`.io`/`.mem`/`.cache`，128 GB/s 单向）、2×400GbE PAM4 SerDes PHY + PCS；主 Die 预留双 UCIe 端口支持横向拼装两颗 IO Chiplet（`KVC-1000X`） |
| **整卡封装功耗** | 2.5D 有机硅桥（总硅片 306 mm²） | 标准 FHFL PCIe Gen6 / OAM 形态，**205 W** 典型 / **250 W** TDP（计入 8×128 GB DDR5 RDIMM 约 273 W） |
| **原生多注意力支持** | 硬件布局 + L2 近存加速 | `ATTN_GQA`（MHA/GQA/MQA）、`ATTN_MLA`（DeepSeek 潜在向量 `c_KV`+`k_R` 原生不膨胀 + `k_R` FP8 精度保护 + SoA 重排）、`ATTN_SWA_SINK`（硬件 `OP_SWA_EVICT` 钉选 Sink + 环形窗口回收）、`ATTN_HYBRID_LIN`（自动钉选固定循环状态 + 分页全注意力 KV）、`ATTN_SPARSE`（NSA/Quest 块摘要硬件 Top-K 打分，将冷解码 PCIe 带宽压低 8–16×） |

---

## 端到端验收实证（一键脚本 `./scripts/verify_all.sh`）

| 验收维度 | 实测结果 | 门槛 / 证据 |
| --- | --- | --- |
| **锚定模型收益（DeepSeek-V3 MLA / Qwen3-72B & 235B GQA，128K–1M）** | 有效 KV 容量 **9.8×–21.8×**；多轮前缀命中 TTFT 降低 **77.4%–90.3%**；三年单位 token TCO 降低 **75.4%–89.9%** | 门槛 ≥8× / ≥50% / ≥30% → **PASS**（[`reports/sim_ppa_tco_report.json`](reports/sim_ppa_tco_report.json)） |
| **非占优边界诚实披露** | 显式识别 8K 零复用短上下文（TCO **-2.8%**，HBM 已够用）与 512K 纯稠密 BF16 冷解码（TCO **-369.4%**，PCIe6 瓶颈；切 Sparse NSA L2 NDP 后转为 **+85.7%**） | ≥2 类边界工况完整披露 → **PASS** |
| **在线量化数值精度（重尾 Key + 普通 Value/MLA）** | FP8-E4M3 **0.999644**；INT8 **0.999979**；INT4+Outlier 保护 **0.998165–0.998768** | ≥0.998 / ≥0.998 / ≥0.990 → **PASS**（`pytest sim/tests` 12/12） |
| **Verilator RTL Lint 与 8 项顶层硬件套件** | `verilator --lint-only -Wall` **0 warnings**；11,151 周期 **8/8 PASS**（64/64 黄金向量位精确、5 类注意力与 SWA/Hybrid、L2 NDP Top-K/MLA 位精确、DDR5→RDMA→NVMe-oF 零主机迁移、UCIe CRC 故障注入自动重传、DDR5 SECDED 1-bit 透明纠错与 2-bit UE+IRQ、100 笔 35% 随机背压压力零死锁） | **PASS**（[`reports/rtl_verify_report.json`](reports/rtl_verify_report.json)） |
| **Yosys 0.33 标准单元综合（ABC `cmos2`）** | **8/8 模块 PASS**：`kv_quant_engine` 63.7 kGE（16 路并行 +40% 绕线约 **6.48 mm²**，落入 16 mm² N4 预算）、`kv_chip_top` RTL 切片 **175,840 cells / 33,515 FFs / ~682.5 kGE（~3.10 mm²）** | **PASS**（[`reports/rtl_synth_report.json`](reports/rtl_synth_report.json)） |
| **软硬协同栈与实时 Verilator RTL 联合仿真** | Python `KVChipDriver` + 类 vLLM/SGLang/Mooncake `KVCacheOffloadConnector` 在 `SimBackend` 与实时编译的 `kv_chip_top` RTL 上 **5/5 PASS**，输出 **100% 位精确一致** | **PASS**（[`reports/sw_cosim_report.json`](reports/sw_cosim_report.json)） |

---

## 快速复现

```bash
# 1. 安装开源 EDA 工具链与 Python 依赖（Ubuntu 24.04 / Debian）
sudo apt-get update && sudo apt-get install -y --no-install-recommends \
  verilator yosys iverilog python3-numpy python3-pytest

# 2. 一键运行全部 5 关验收门禁
./scripts/verify_all.sh

# 3. 本地查看离线交互式架构与 PPA/TCO 评估面板
python3 -m http.server 8080 -d web
```

---

## 开源许可

本项目采用 [Apache License 2.0](LICENSE) 协议开源。
