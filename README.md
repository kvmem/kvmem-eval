# KVMem-Eval：通用跨模型、跨量化与跨引擎标准化评测库

> **在线交互式帕累托看板**：https://kvmem.github.io/kvmem-eval/  
> **BF16 12 域参考文件仓（ModelScope）**：`kvmem/kvmem-eval-refs`  
> **社区提交新量化结果（无需 KVMem）**：见 [CONTRIBUTING.md](CONTRIBUTING.md)  
> **评测体系架构图**：https://kvmem.github.io/kvmem-eval/arch.html  
> **完整 PDF 评测报告**：https://kvmem.github.io/kvmem-eval/KVMem_Eval_Report_V2.pdf  
> **主项目仓库**：[kvmem/kvmem](https://github.com/kvmem/kvmem)

**KVMem-Eval** 是一套面向社区开放的第三方量化保真度与跨引擎评测框架，**不强制依赖 KVMem**——无论你使用 `llama.cpp`、`PolyStrata`、`Basalt (STQ)`、`ik_llama.cpp` 还是 `ExLlamaV3`，都可以直接基于我们托管在 ModelScope 的 **原生 BF16 12 域参考 logits** 跑出严格同口径的 KLD / Top-1 / 最差单域短板数据，并通过 GitHub PR 自动合入线上帕累托看板。

---

## 快速参与：3 步提交你的量化评测结果（PR 自动校验并上线）

1. **下载原生 BF16 12 域 `.kld` 参考文件（免重跑 100GB+ BF16）**：
   ```bash
   modelscope download --dataset kvmem/kvmem-eval-refs --include "Qwen4-35B-A3B-BF16/*" --local_dir ./refs
   ```
2. **用你本地的 `llama-perplexity` 或 `basalt-bench` 一键跑分并生成标准 JSON**：
   ```bash
   python3 scripts/eval_kld_submit.py \
     --family Qwen4-35B-A3B --id q4_my_quant --name "Qwen4-35B-A3B MyQuant" \
     --format "MyQuant 3.0bpw" --quant-method "MyQuant v1" \
     --url "https://huggingface.co/org/repo" --inference-engine "PolyStrata" \
     --eval-engine llama.cpp --bin /path/to/llama-perplexity \
     --model /path/to/model.gguf --ref-dir ./refs/Qwen4-35B-A3B-BF16
   ```
3. **本地自检并提交 PR**（GitHub Actions 自动校验 12 域数学一致性并生成帕累托对比表，合并后自动更新看板）：
   ```bash
   python3 scripts/validate_submissions.py
   ```

完整细则与防造假校验规范见 [CONTRIBUTING.md](CONTRIBUTING.md) 与 [schema/kld_submission.schema.json](schema/kld_submission.schema.json)。

---

## 一、四层金字塔评测架构

| 层级 | 核心目标 | 吸纳的顶会与社区标杆 | 关键产物 |
| :--- | :--- | :--- | :--- |
| **Layer 1：8 域分布保真度** | 量化偏向画像（避免只刷 `WikiText-2` 掩盖代码/中文/数学/JSON 掉点） | `llama-perplexity --kl-divergence`、`ExLlamaV3 qbench`、8 域分层语料（`en_wiki` / `zh_long` / `code_multi` / `math_cot` / `tool_json` / `long_ctx_needle` / `reasoning_trace` / `multilingual_i18n`） | Mean / P95 / P99 KLD、Top-1 & Top-5 Agreement、$\Delta$PPL、**量化偏向指数 QBI**、8 维雷达图 |
| **Layer 2：顶会权威客观基准** | 推理、代码、长上下文、指令遵循与 Agent 真实能力 | **RULER** (COLM'24)、**NoLiMa** (ICLR'25 非词面语义检索)、**LongBench-v2** (ACL'25)、**GPQA-Diamond** (COLM'24)、**AIME 24/25**、**MATH-500** (ICLR'24)、**LiveCodeBench** (ICLR'25)、**EvalPlus** (NeurIPS'23)、**SWE-bench Verified** (ICLR'24)、**BFCL-v3** (Berkeley)、**IFEval** (Google)、**RT100** 抗压套件 | 100% 确定性程序化判分（零裁判模型漂移） |
| **Layer 3：固定金丝雀实战库（C1–C8）** | 一眼可见的审美、空间几何、Shader 严苛度、复杂前端状态机、算法与多模态能力 | **C1 雨夜日式便利店 3D 三渲二**、**C2 Kerr 黑洞 WebGL2/GLSL**、**C3 旋转六边形物理碰撞**、**C4 实时量化交易与盘口撮合终端**（Canvas2D K 线 + 深度盘口 + 下单状态机）、**C5 骑车鹈鹕 SVG** (Simon Willison)、**C6 LRFU+TTL 页缓存（20 隐藏单测）**、**C7 高约束中文规范**、**C8 多模态 5 图集** | 跨平台 Headless Chrome CDP 自动验报错/非黑屏/拖拽下单交互 + 多模型并排截图对比墙 |
| **Layer 4：系统性能与显存门禁** | 严格对齐 **KVMem 32K/4K** 预算的消费级卡适配判定 | 0.5s `nvidia-smi` 高频采样 + 4K/32K/64K Prefill & Decode + DFlash2 接受率 + Prefix Cache Hit | `16GB_WINDOWS_SAFE` / `16GB_LINUX_SAFE_WIN_TIGHT` / `24GB_SAFE` 门禁 + 帕累托图 |

---

## 二、三档效率分层（兼顾多样性与耗时）

| 档位 | 单卡 A100 预计耗时 | 4 卡并行耗时 | 适用场景 |
| :--- | :---: | :---: | :--- |
| `--tier smoke` | **~6 分钟** | ~2 分钟 | 每次合 PR、改算子、拿到新量化模型快速初筛 |
| `--tier standard` | **~28 分钟** | **~8 分钟** | **发版前验收、跨量化选型（EXL3 vs IQ3\_S vs Q4）、跨引擎对比（llama.cpp vs NInfer）** |
| `--tier deep` | ~45 分钟 | ~12 分钟 | 论文实验、128K 长上下文算法与上下文插件大重构 |

---

## 三、标准使用流程（Quickstart）

### 1. 查看完整四层评测目录
```bash
python3 run_eval.py list-benchmarks
```

### 2. 构建并 SHA-256 锁定 8 域 Layer 1 语料包（只需跑一次）
```bash
# 在线优先拉取官方 HF 切片，离线自动回退至确定性内置高质量语料
python3 run_eval.py build-corpus --profile standard_chars --source auto --out-dir artifacts/corpus_v1
```

### 3. 对 BF16 参考模型一次性导出 Logits 缓存（每个基座模型只需跑一次！）
```bash
# 方式 A（最推荐，llama.cpp 全词表精确 KLD + Top-1）：
python3 run_eval.py dump-ref \
  --backend llama-perplexity \
  --perplexity-bin /path/to/llama-perplexity \
  --model /path/to/BaseModel-BF16.gguf \
  --corpus-dir artifacts/corpus_v1 \
  --ref-dir artifacts/ref_glimmer15_bf16

# 方式 B（跨引擎通用：NInfer / vLLM / ExLlamaV3）：
python3 run_eval.py dump-ref \
  --backend openai-echo \
  --base-url http://127.0.0.1:8000 \
  --model Muse-Glimmer-1.5-30B-BF16 \
  --corpus-dir artifacts/corpus_v1 \
  --ref-dir artifacts/ref_glimmer15_echo
```

### 4. 对任意候选量化/引擎运行标准化评测
```bash
# 统一使用标准 KVMem 32K/4K 预算启动目标服务后执行：
python3 run_eval.py run \
  --tier standard \
  --tag exl3_3.5bpw_df2 \
  --model Muse-Glimmer-1.5-30B \
  --base-url http://127.0.0.1:18088 \
  --corpus-dir artifacts/corpus_v1 \
  --ref-dir artifacts/ref_glimmer15_bf16 \
  --gguf-path /path/to/Muse-Glimmer-1.5-30B-exl3-3.5bpw.gguf \
  --out-dir runs/exl3_3.5bpw_df2
```

### 5. 多模型/多量化横向对比（一键出 8 维雷达图 + 帕累托图 + 截图对比墙 + Markdown 报告）
```bash
python3 run_eval.py compare \
  runs/meta_q4_k runs/exl3_3.5bpw_df2 runs/gsq_rco_iq3_s \
  --out-dir reports/glimmer15_compare_v1
```

### 6. 本地完整性自测（无需 GPU）
```bash
python3 -m unittest discover -s tests -v
node --check kvmem_eval/layer3_canaries/verify_cdp.mjs
```

详细学术依据、公式定义与硬件门禁标准见 [BENCHMARK_SPEC.md](BENCHMARK_SPEC.md)。
