# GPU恢复、成本测量与基线启动（2026-10-30）

已按实例切换交接记录先核对文件、代码、环境和计划。M0/M2工程完成、M1 Rain200L可开发；M3受控基线训练进行中、M4仅迁移模型的CPU两场景探索。M5–M8未开始，最终测试保持封存。

## 恢复与正确性

用户明确已更换GPU实例；数据盘文件、manifest、checkpoint及交接快照SHA256一致。GPU为RTX A4000 16GiB、驱动580.82.07，torch2.3.0+cu121/CUDA12.1，NumPy1.26.4。复用数据盘venv，未改KV环境。

GPU原始默认后端允许cuDNN TF32，训练后权重随机31×35图CPU/GPU最大差0.0023349，超本项目容差。保留首次失败，配置v2明确关闭matmul/cuDNN TF32后最大差1.1921e-6，GPU所有注意力只读抓取精确身份、rho1 gather通过。默认cuDNN某候选执行计划报告不支持后回退，前向/反向均完成且有限；未靠吞掉异常继续错误计算。

CPU46项模型/指标检查和9项数据/控制回归再次通过。v2 GPU独立恢复检查随机状态与loss一致，更新参数最大差7.45e-9，按FP32容差通过；deterministic=False，不承诺逐bit复现。SIGTERM工程检查完成第41步保存latest，未误报完整训练。

## 成本与配置

| 条件 | v2实测 |
|---|---:|
| patch / microbatch / 累积 | 128 / 2 / 4 |
| 精度 | FP32，TF32关闭 |
| 排除首步更新中位秒数（含数据/传输） | 0.8052 |
| 30独立场景全图验证秒数 | 8.499 |
| 训练峰值allocated GiB | 3.322 |
| 含验证reserved峰值 GiB | 4.969 |
| 50000更新+50轮面板验证估算小时 | 11.30 |

保存、最终180图指标计算、热状态与长期I/O变化另计；这是短测估算，非完成时长。v1初测约10.1小时估算已由v2约11.3小时取代，历史保留。

正式基线采用已准备的随机seed100、L1/AdamW/cosine、train1620/dev180/封存test200、50000更新项目日程；不称官方SPAD600000步复现。从重新随机初始化的v2第30步继续剩余49970步，v1短测和恢复回归步骤不累加到正式训练。学习率不重置。

## 运行与阶段更新

正式运行目录：`/root/autodl-tmp/adaptive_transformer/runs/m3_baseline_rain200l_v2_seed100`。

监督状态/训练日志：同名`_supervisor/status.json`与`training.log`。训练目录`progress.json`每10步更新，验证每1000步，保留best/latest/final。监督进程在1000/10000/25000/50000开发验证里程碑向Project_State追加；完成后评测best全部180对dev并生成逐图连续RGB/Y8指标和报告，成功后再追加阶段完成。异常与中断独立记录，不把训练启动当M3完成。

查询命令：

```bash
cd /root/autodl-tmp/adaptive_transformer/project
/root/autodl-tmp/adaptive_transformer/envs/astv2-cpu/bin/python monitor_baseline.py
```

后续M4配置已预写`configs/diagnostic_followup_v1.json`：先8个、再30个独立dev场景，早/中/晚decoder首块，head0，25%删除和简单/随机控制；另补GT辅助可靠性可行性诊断及常数/打乱控制。该配置尚未执行，须先审查受控基线曲线/质量。GT辅助图不是可部署推理，也不是数学最优上界。

## 未完成边界

未取得受控训练完成结果；当前无方法提升、稀疏收益或GPU加速结论。官方SPAD全结果、测试集版本对应、手动上传来源页面与MATLAB完整核验仍待推进。下一步不根据封存测试或少数成功图选模块。
