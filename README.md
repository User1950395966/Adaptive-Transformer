# AST-v2 去雨研究：执行工程

进度主记录（仅追加）：`/root/autodl-fs/adaptive_transformer/Project_State.md`。
研究计划位于同一文档目录。实验协议见 `protocol.md`，CPU 检查见 `smoke_report.md`。

全部实验文件在 `/root/autodl-tmp/adaptive_transformer`；当前只运行 CPU。
上游固定提交在 `common.py` 校验，源码保持原样。环境是数据盘 venv，复用基础环境包；恢复实例需先检查 `environment.lock` 和 `inventory.json`，不能假定基础环境完全相同。

```bash
cd /root/autodl-tmp/adaptive_transformer/project
export CUDA_VISIBLE_DEVICES=''
PY=/root/autodl-tmp/adaptive_transformer/envs/astv2-cpu/bin/python
"$PY" smoke_test_astv2.py
"$PY" -m unittest discover -s tests -v

# 仅两对作者公开训练样例，是工程夹具，不能视为完整数据或开发基线。
"$PY" verify_dataset.py \
  --root ../datasets/Rain200L_author_train_fixture \
  --source 'cschenxiang/NeRD-Rain pinned public training examples' \
  --fixture-only --output ../manifests/rain200l_author_train_fixture

"$PY" infer.py \
  --input ../datasets/Rain200L_author_train_fixture/train/input \
  --weights ../checkpoints/official/rainStreak_ASTv2_hf_demo.pth \
  --output ../runs/m2_real_fixture/predictions

"$PY" evaluate_derain.py \
  --manifest ../manifests/rain200l_author_train_fixture/pairs.jsonl \
  --root ../datasets/Rain200L_author_train_fixture \
  --predictions ../runs/m2_real_fixture/predictions \
  --split engineering_fixture --output ../runs/m2_real_fixture/evaluation
```

`official_y8` 是 Python 移植，MATLAB 交叉核验待办；PNG 不能还原连续浮点指标。后续干预必须在量化前保留连续输出并独立报告 MSE 变化。

已获取权重来自作者 README 链接的第三方 Hugging Face 演示，通过 HF 镜像下载并核对公开 LFS SHA256；与百度官方原文件是否相同未验证。来源和哈希见权重旁 `.source.json`，不称为完整官方结果复现。

当前尚无完整 Rain200L、SPAD 对应测试集、受控训练 checkpoint、可信基线报告或机制研究结论。不要用工程 fixture 的数值选择可靠性模块、层或稀疏预算。
