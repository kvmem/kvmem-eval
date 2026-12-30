# 向 KVMem-Eval 贡献量化评测数据（社区提交指南）

欢迎任何使用 **`llama.cpp`、`PolyStrata`、`Basalt (STQ)`、`ik_llama.cpp` 或其他推理引擎**的开发者提交新的量化模型评测结果！

本仓库采用 **零服务器 · 纯 GitHub PR** 工作流：你只需下载 ModelScope 上的原生 BF16 参考文件、跑一条脚本生成标准 JSON 并提交 PR，GitHub Actions 会自动完成数学校验与帕累托排名预览，合并后线上看板（https://kvmem.github.io/kvmem-eval/）将自动更新。

---

## 第一步：下载原生 BF16 12 域参考文件（ModelScope）

每个基座模型只需下载一次参考 `.kld` 文件（单文件 3–6 GB，12 域合计约 45–50 GB），**无需自己拉取 100GB+ 的 BF16 权重重新推理**：

```bash
pip install modelscope

# 示例：下载 Qwen4-35B-A3B 的 12 域原生 BF16 参考 .kld 文件
modelscope download --dataset KVMem/kvmem-eval-refs \
  --include "Qwen4-35B-A3B-BF16/*" \
  --local_dir ./refs
```

> 12 域标准语料（`artifacts/corpus_v2_12dom/`）已直接包含在本仓库中，脚本会自动校验其 SHA256（`73942bcd213f...`），确保全球提交者评测的是完全一致的 73,728 tokens。

---

## 第二步：运行一键评测脚本（不依赖 KVMem）

支持你本地任意兼容版本的 `llama-perplexity` 或 `basalt-bench`：

### 方式 A：`llama.cpp` / `ik_llama.cpp`（GGUF / EXL3）
```bash
python3 scripts/eval_kld_submit.py \
  --family Qwen4-35B-A3B \
  --id q4_my_quant_3bpw \
  --name "Qwen4-35B-A3B MyQuant 3.0bpw" \
  --format "MyQuant 3.0bpw" \
  --quant-method "MyQuant v1 (12-30)" \
  --url "https://huggingface.co/org/repo" \
  --inference-engine "PolyStrata" \
  --eval-engine llama.cpp \
  --bin /path/to/llama-perplexity \
  --model /path/to/model-00001-of-00002.gguf \
  --ref-dir ./refs/Qwen4-35B-A3B-BF16
```

### 方式 B：`Basalt`（如 RTX 5090 / Blackwell 跑 STQ `.basalt` 权重）
```bash
python3 scripts/eval_kld_submit.py \
  --family Qwen4-35B-A3B \
  --id q4_stq_3.0bpw_16gb \
  --name "Qwen4-35B-A3B STQ 3.0bpw (16GB)" \
  --format "STQ PAIR1 v8" \
  --quant-method "STQ v3 (12-26)" \
  --url "https://huggingface.co/florian862-art/Qwen4-35B-A3B-STQ-Basalt" \
  --inference-engine "Basalt" \
  --eval-engine basalt \
  --bin /path/to/basalt-bench \
  --model /path/to/Qwen4-35B-A3B-STQ-3.000bpw-16GB.basalt \
  --ref-dir ./refs/Qwen4-35B-A3B-BF16
```

脚本会自动记录：
- 权重精确字节数（`file_size_bytes`）与文件头 SHA256（`header_sha256`），防止同仓库不同版本混淆；
- 12 域逐域 KLD、Top-1 一致率、误差棒与原始输出摘录（`raw_stdout_excerpt`）；
- 自动输出标准提交文件至 `submissions/<family>/<id>.json`。

---

## 第三步：本地自检并提 PR

```bash
python3 scripts/validate_submissions.py
```

校验通过后，将新增的 `submissions/<family>/<id>.json` 提交 Pull Request 即可：
1. GitHub Actions（`Validate KLD Submissions`）会自动校验 Schema、语料哈希、12 域数学一致性与原始日志；
2. 机器人会在 PR 下自动回复新模型对比当前帕累托前沿的排名表；
3. 维护者审核合并 `main` 后，Actions 会自动重新构建并部署线上看板。

---

## 规范要求（必读）
1. **只接受原生 BF16 基准**：所有 KLD / Top-1 必须基于 ModelScope 官方 BF16 `.kld` 参考文件计算，不接受 INT4/Q4 近似基准。
2. **禁止编造或估算显存**：如果只跑了 KLD 没实测服务端峰值显存，请不要传 `--vram-solo-gib`（保持 `null`），看板会如实留空。
3. **版本精确标注**：如果同一 HF 仓库内不同目录更新日期不同（如 Unsloth 部分档位为 Dynamic v3.5、部分仍为 Dynamic 2.0），请在 `--quant-method` 中准确注明。
