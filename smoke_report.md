# M2 CPU 工程报告（2026-10-29）

状态：原模型、推理入口、诊断仪器和数学回归通过。随机初始化检查不构成可信基线或研究机制证据。

固定上游：`62f56aacb6fcb3e7f6a8755b693fd5dea6097111`。SPAD 结构参数，8,996,076 参数，14 个注意力层。CPU/FP32，2 线程，未调用 CUDA。

## 验证

`smoke_test_astv2.py` 共 44 项通过，原始日志 `runs/m2_smoke/smoke.json`。

- 32×32、64×64 随机前向：形状正确、有限值、重复精确一致。
- 14 层同时启用诊断：输出最大绝对差 0.0；抓取张量无计算图并移至 CPU。
- rho=1 全模型、r=1 选中层：恢复原输出；空间常数可靠性归一化后抵消。
- B 列 mask=V 行 mask；手工带符号矩阵及 14 层张量的 gather/mask 等价。
- 非零删除改变输出，离开 context 及异常退出均恢复原 forward。
- 31×35、1×1、2×9、8×8 填充/裁回正确；极小图使用 replicate。
- strict checkpoint roundtrip 通过；缺失键拒绝。真实演示权重加载另见 `demo_checkpoint.json`。
- 相同图 PSNR=inf、已知 RGB 误差 PSNR=20 dB、SSIM 相同图/常数样例、MATLAB Y8 固定色块、PNG round-to-even 通过。

单次首个 32×32 前向约 1.005s，后续 64×64 约 0.288s，包含首次运行差异，**不能作为正式效率基准或训练时长外推**。

## 实现与限制

- 上游不改动，`upstream_patch.diff` 为空；单文件动态导入避开 BasicSR 训练依赖。工程实现放 project。
- `capture_attention.py` 用受限 context 暂时替换选中 Attention.forward，严格对照原计算顺序；退出必恢复。不是无侵入 hook，须保留身份回归。
- `infer.py` 要求训练后权重、CPU strict 加载；记录源码/配置/权重/输入/输出哈希与 padding。
- `metrics.py` 和 `evaluate_derain.py` 提供显式协议和逐图均值；没有 MATLAB/作者输出，Y8/SSIM 仍为尚未完全交叉核验的 Python 移植。
- `weighted_normalize` 是公式回归工具，尚无可靠性预测头、训练或效果结论。尚未实现批量干预研究，不把工程检查标为 M4 完成。
