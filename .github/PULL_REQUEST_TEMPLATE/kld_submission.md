## 量化模型 KLD / Top-1 评测结果提交

- **基座模型系列**：`Qwen4-35B-A3B` / `Glimmer-1.5-30B`
- **提交的模型与量化版本**：
- **公开模型仓库链接（HF / ModelScope）**：
- **使用的评测引擎与硬件**：（如 `llama.cpp` / `Basalt` / `ik_llama.cpp`，GPU 型号）

### 提交前自检（GitHub Actions 会自动二次校验）
- [ ] 已使用官方 `artifacts/corpus_v2_12dom/`（未修改，SHA256 一致）
- [ ] 已使用 ModelScope `kvmem/kvmem-eval-refs` 提供的原生 **BF16** `.kld` 参考文件
- [ ] 提交文件由 `scripts/eval_kld_submit.py` 自动生成，位于 `submissions/<family>/<id>.json`
- [ ] 包含权重溯源信息（`file_size_bytes`、`header_sha256`）与每域原始输出摘录（`raw_stdout_excerpt`）
- [ ] 已在本地通过 `python3 scripts/validate_submissions.py`
- [ ] 若未实测服务端峰值显存，`vram_solo_gib` 保持为 `null`（绝不估算）
