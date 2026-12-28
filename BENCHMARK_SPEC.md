# KVMem-Eval 学术设计规范与指标定义（BENCHMARK\_SPEC v1.0）

本文档定义 `kvmem-eval` 四层评测体系的数学口径、顶会基准选型依据以及消费级硬件准入门禁，确保跨模型、跨量化算法（EXL3 / GGUF K-Quants / IMatrix / GSQ-RCO / AWQ / NVFP4）与跨推理引擎（`llama.cpp` / `NInfer` / `vLLM` / `ExLlamaV3`）的结果具备长期可比性。

---

## 1. Layer 1：分领域分布保真度与量化偏向诊断

### 1.1 为什么不能只看 WikiText-2 PPL？
社区大量量化评测仅报告英文 `WikiText-2` 困惑度（PPL），但已有大量研究与实践表明：
1. **校准集过拟合（Calibration Overfitting）**：基于英文维基校准的量化方法在 `WikiText-2` 上表现极佳，但在**中文长文、严格代码语法、竞赛数学数字 Token、JSON 工具调用 Schema** 上可能出现 2×–4× 的 KL 散度飙升；
2. **尾部崩塌（Tail Logit Collapse）**：均值 KLD 很低但 `P99 KLD` 很高时，模型在关键分支 Token（如括号闭合、Shader 函数名、数值关键位）极易发生不可逆的生成偏轨。

### 1.2 核心数学指标
记 $P_{\text{ref}}(\cdot \mid x_{<t})$ 为 BF16 原模型在位置 $t$ 的词表概率分布，$P_{\text{cand}}(\cdot \mid x_{<t})$ 为待测量化模型或引擎的输出分布：

1. **Token 级前向 KL 散度（Forward KLD）**：
   $$\text{KLD}_t = D_{\mathrm{KL}}\!\left(P_{\text{ref}} \,\|\, P_{\text{cand}}\right) = \sum_{v \in \mathcal{V}} P_{\text{ref}}(v \mid x_{<t}) \log \frac{P_{\text{ref}}(v \mid x_{<t})}{P_{\text{cand}}(v \mid x_{<t})}$$
   同时报告均值（`mean_kld`）、中位数（`median_kld`）、以及尾部风险指标 `p95_kld` 与 `p99_kld`。
2. **Top-1 / Top-5 一致率（Top-k Agreement）**：
   $$\text{Top-1 Agree} = \frac{1}{T}\sum_{t=1}^{T} \mathbb{I}\!\left[\arg\max_v P_{\text{ref}}(v \mid x_{<t}) = \arg\max_v P_{\text{cand}}(v \mid x_{<t})\right]$$
   $$\text{Top-5 Agree} = \frac{1}{T}\sum_{t=1}^{T} \mathbb{I}\!\left[\arg\max_v P_{\text{ref}}(v \mid x_{<t}) \in \operatorname{Top5}\!\left(P_{\text{cand}}(\cdot \mid x_{<t})\right)\right]$$
3. **量化偏向指数（Quantization Bias Index, QBI）**：
   在 8 个固定领域 $d \in \mathcal{D}_8$ 上分别测得 $\overline{\text{KLD}}_d$，定义：
   $$\text{QBI} = \frac{\max_{d \in \mathcal{D}_8} \overline{\text{KLD}}_d}{\min_{d \in \mathcal{D}_8} \overline{\text{KLD}}_d}$$
   - $\text{QBI} \le 1.8$：领域均衡、无明显量化偏科；
   - $\text{QBI} > 2.5$：存在显著领域偏科，需结合 8 维雷达图排查受损领域（如 `zh_long` 或 `code_multi`）并调整校准集或敏感层比特分配。

### 1.3 经验参考门禁（30B 级 Dense 模型）
- **优秀（准无损级）**：Macro KLD `< 0.025`，Top-1 Agreement `> 96.5%`，QBI `< 2.0`（如 Honkware EXL3 3.5–4.0 bpw、Meta Q4\_K）；
- **可用（16GB 消费卡甜点）**：Macro KLD `0.025 – 0.055`，Top-1 Agreement `94.0% – 96.5%`（如 EXL3 3.0 bpw、GSQ-RCO IQ3\_S）；
- **高风险告警**：任一领域 KLD `> 0.10` 或 Top-1 `< 91%`（长 CoT、GLSL Shader、严格 JSON 极易出现结构性崩溃）。

---

## 2. Layer 2：吸纳的顶会与社区权威基准清单

| 基准 | 出处 / 权威性 | 考察核心能力 | 量化敏感度 | 评测实现 |
| :--- | :--- | :--- | :---: | :--- |
| **RULER** | NVIDIA, **COLM 2024** | 16K–128K 长上下文综合（Multi-Key/Multi-Value NIAH、变量追踪 VT、高频词 FWE/CWE、多跳 QA） | 高 | 内置零依赖确定性生成器与判分器 |
| **NoLiMa** | Adobe/CMU, **ICLR 2025** | **非词面语义长距检索**（问题与针句零关键词重叠，专测 KVMem QSA 语义页召回） | 极高 | 内置确定性 12 组跨语义对生成器 |
| **LongBench-v2** | THUDM, **ACL 2025** | 深度长文/多文档/代码库理解（单选精确判分） | 高 | 标准 HF / 本地 JSONL 适配器 |
| **GPQA-Diamond** | **COLM 2024** | 博士级物理/化学/生物多步推理（社区公认低比特量化首要照妖镜） | **极高** | 固定 seed 50 题快测 / 198 题全量 |
| **AIME 2024/2025** | MAA / 前沿模型标配 | 竞赛数学精确 3 位整数解（000–999，零歧义） | **极高** | 精确整数提取判分 |
| **MATH-500** | OpenAI, **ICLR 2024** | 符号代数与竞赛数学（`\boxed{}` + SymPy 等价性校验） | 高 | 固定 50 题快测 / 500 题全量 |
| **LiveCodeBench** | **ICLR 2025** | 防污染算法竞赛编程（沙箱执行单测） | 高 | 沙箱子进程单测执行 |
| **EvalPlus (HumanEval+)** | **NeurIPS 2023** | 80× 强化边界用例的代码生成验证 | 中高 | 沙箱子进程单测执行 |
| **SWE-bench Verified Mini** | **ICLR 2024** / OpenAI | 真实开源仓库多文件缺陷定位与补丁修复 | **极高** | 固定 10 题清单 + pytest 接口 |
| **BFCL-v3** | **Berkeley Gorilla** | 函数调用 AST 参数校验、多轮依赖与无关拒答 | 高 | AST 与拒答双判分 |
| **IFEval** | **Google Research** | 25 项纯程序化硬格式/字数/禁词/JSON/中英约束 | 高 | 内置 25 题零裁判确定性校验器 |
| **KVMem-RT100 / Tool-Chain** | KVMem 课题组自建 | 多语言/压缩单行/表格聚合/时序覆盖/抗偷懒 100 题红队压测 | 高 | 内置 4 步工具链 + RT100 桥接 |

---

## 3. Layer 3：固定金丝雀实战题库（C1–C8）

所有视觉与交互题（`C1–C5`）均由跨平台 Headless Chrome CDP 脚本 `verify_cdp.mjs` 自动执行：
1. **零错误硬门禁**：Console Error = 0、Uncaught Exception = 0、WebGL/GLSL 编译报错 = 0；
2. **非黑屏渲染校验**：真实截取渲染 PNG 并校验画面非空白；
3. **真实交互帧差校验**：模拟真实鼠标左键拖拽（C1 并保存第二视角 `_orbit.png`）、滚轮缩放、滑块拖动与按钮点击，校验交互确实改变了画面像素或 DOM 遥测；
4. **C1 零 UI 门禁**：校验页面可见文本长度 = 0、按钮/滑块数 = 0。

---

## 4. Layer 4：统一硬件口径与显存门禁

所有对比测试默认锁定 **KVMem 标准 32K/4K Quality 预设**（`--kvmem-budget 32768 --kvmem-gen-reserve 4096 -ctk q8_0 -ctv q8_0 -fa on`）：
- **`16GB_WINDOWS_SAFE`**：峰值显存 $\le 14.8\text{ GiB}$（在 Windows WDDM + 桌面/浏览器下稳定不溢出）；
- **`16GB_LINUX_SAFE_WIN_TIGHT`**：$14.8 < \text{Peak VRAM} \le 15.5\text{ GiB}$（Linux 裸卡稳跑，Windows 建议切 16K/2K Speed 档）；
- **`24GB_SAFE`**：$15.5 < \text{Peak VRAM} \le 22.8\text{ GiB}$（RTX 3090 / 4090 / 5090 推荐档）；
- **`GT_24GB_DATACENTER`**：$> 22.8\text{ GiB}$（A100 / H100 / 多卡部署）。
