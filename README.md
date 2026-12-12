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

首轮归档时尚无完整 Rain200L、SPAD 对应测试集、受控训练 checkpoint、可信基线报告或机制研究结论。不要用工程 fixture 的数值选择可靠性模块、层或稀疏预算。

## 2026-10-29 上传后接续状态

上段为首轮归档状态；现已完成 Rain200L 1800/200对及SPAD 6385/1000对解码/配对。Rain200L manifest：`../manifests/rain200l_v1/pairs.jsonl`，1620 train / 180 dev / 200 sealed_test。SPAD训练包仅为子集、原场景身份未知，暂不拆分；对应AST-v2官方测试协议仍待核对。

`intervene_channels.py` 完成两独立Rain200L dev图、一个层/head的CPU小诊断，保留负结果；结论与图表在 `../runs/m4_cpu_pilot_v1/`。`verify_spad_checkpoint.py` 只做固定模型的两张测试候选推理验收。两个脚本都拒绝覆盖旧运行目录。

`train.py` 是受控基线入口；CPU smoke及保存/恢复一致性已验收。CPU不启动正式训练。用户切换可用GPU后，用下列短程试跑测时间和峰值显存；不要保留 `CUDA_VISIBLE_DEVICES=''`，也不要在用户确认切换前执行该命令：

```bash
cd /root/autodl-tmp/adaptive_transformer/project
/root/autodl-tmp/adaptive_transformer/envs/astv2-cpu/bin/python train.py \
  --device cuda --max-steps 30 --probe-validation \
  --output ../runs/m3_gpu_probe_v1
```

30次更新保持拟定50000步调度，报告计入数据/传输的步时、30场景验证时间和训练/含验证峰值显存。拟定预算在测量后确认；正式继续可用 `--resume ../runs/m3_gpu_probe_v1/latest.pth` 与新输出目录，不传max-steps时只运行剩余步数。

数值环境恢复用 `requirements-cpu.txt` 的约束，精确版本见 `environment.lock`。SSIM独立参照通过也不能代替MATLAB/Y8全协议交叉核验。

## 2026-10-30 GPU执行入口

用户已提供GPU。正式配置现为 `configs/baseline_rain200l_v2.json`，关闭TF32；v1探针保留历史，不用于正式基线。v2已完成30步成本测量，正式从其latest继续50000总更新。运行与完成结果由监督入口持久保存：

```bash
/root/autodl-tmp/adaptive_transformer/envs/astv2-cpu/bin/python -u run_baseline_stage.py
```

命令只启动一次；默认监督目录 `../runs/m3_baseline_rain200l_v2_seed100_supervisor/` 的 status.json/training.log 和训练目录的 progress.json 用于查询进度。目录存在时拒绝覆盖。训练完成后自动评测best的180对dev，生成逐图CSV与小型报告，并追加Project_State。1000/10000/25000/50000开发验证里程碑也追加记录；监督错误保存状态，不冒称阶段完成。

如需停机，优先向监督PID发送SIGTERM并确认trainer保存latest及completion；不要直接SIGKILL。恢复需先核对现存日志/最后完整更新和best，再用新输出目录与相同v2配置恢复。运行预算约11.3小时（RTX A4000短测估算），不含最终指标CPU计算等额外成本。

## 2026-10-31 受控基线与M4

基线50000步及180对开发评测已完成；不要重复启动监督训练。只读检查仍用`python monitor_baseline.py`。基线曲线/失败样例由`review_baseline.py`保存至`runs/m3_baseline_review_2026-10-31/`。

M4执行前配置`configs/diagnostic_execution_v1.json`继承旧预声明，冻结训练集残差归一化、区域规则及单通道层。`diagnose_controlled.py`拒绝覆盖已有`runs/m4_controlled_v1/`，30场景逐个保存结果；`summarize_controlled.py`在完成后做按场景配对汇总、图表和小型报告。新的实验应使用新版本/新运行目录；不能删除旧目录后冒充首次执行。GT辅助可靠性是诊断，不可用于部署或最终测试推理。

## 仓库边界与复现

本仓库只提交可审查的源码、配置、测试和小型说明。数据集、下载包、模型权重、运行日志、缓存、SQLite ledger、虚拟环境和生成图表保留在本地工作区，不应提交到 Git；仓库根目录的 `.gitignore` 已覆盖常见执行产物。

代码默认使用以下相邻目录布局：

```text
../datasets/       # 数据集与工程 fixture
../manifests/      # 数据清单与哈希
../checkpoints/    # 模型权重
../runs/           # 训练、评估和审计输出
../envs/           # 本地 Python 环境
```

研究阶段文档和证据归档位于 `/root/autodl-fs/adaptive_transformer`，不是本仓库的 Git 子目录。脚本中的绝对路径是当时实验环境的来源锁定记录；在其他机器运行前，应通过命令行参数、配置文件或等价目录布局重新绑定这些路径，不能把本地归档路径当作公开数据依赖。

推荐先安装 `requirements-cpu.txt` 中的增量依赖，再执行：

```bash
python -m py_compile $(find . -type f -name '*.py' -not -path './.git/*')
python -m unittest discover -s tests -v
```

测试和 smoke 命令只验证工程契约；它们不代表完整数据集、正式训练结果或 sealed test 评测。
