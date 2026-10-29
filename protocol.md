# 实验协议 v0.1（2026-10-29，CPU 准备阶段）

## 研究与来源锁定

主线：退化可靠性引导的稀疏通道注意力图像去雨。先取得可信权重与诊断证据，再决定校准与稀疏化。当前不声称任何质量提升或加速。

- 上游：https://github.com/joshyZhou/ASTv2
- 固定提交：`62f56aacb6fcb3e7f6a8755b693fd5dea6097111`
- 结构：读取固定提交 `Deraining/Options/Deraining_ASTv2_spad.yml` 的 `network_g`；不能使用类默认结构。
- 上游目录保持原样。本项目以 importlib 直接载入单个架构文件，绕过 BasicSR 的训练依赖和 CUDA 测试入口。本地逻辑放在 project；补丁、文件哈希和运行记录随报告保存。

## 存储与运行

所有代码、环境增量、缓存、数据、权重、运行输出位于 `/root/autodl-tmp/adaptive_transformer`。小型报告和追加进展保留于 `/root/autodl-fs/adaptive_transformer`。

仅使用 CPU，默认 2 个 PyTorch 线程。环境 `envs/astv2-cpu` 是 `--system-site-packages` venv，复用基础环境已有的 torch/numpy/Pillow/PyYAML，新增依赖只装入数据盘；未改动 KV 环境。它不完全独立，需同时保存基础包版本和 Python 路径。

初始磁盘可用约 50 GiB。环境/源码预算 8 GiB，检查点/诊断/输出 10 GiB，预留 10 GiB。下载必须记录大小，考虑压缩包与解压峰值；不自动获取完整 SPAD 训练集。

## 三条实验线

1. A：官方 SPAD 权重与对应 `real_test_1000` 协议。来自作者链接的第三方 demo 权重须独立标注来源；未与百度官方文件做哈希比对，不能声称二进制相同。
2. B：Rain200L 官方训练部分按 clean 场景留出约 10% 开发集，seed=20261029。先按 clean 解码像素哈希合并重复，再结合来源身份审计；相似裁剪或语义场景尚需人工检查，不能用像素哈希证明无内容泄漏。官方测试部分封存，不参与层、预算或方法选择。
3. C：SPAD 对应训练协议下的后续主验证；当前不下载全量、不开始训练。

SPAD 权重在 Rain200L 上的推理是跨数据集迁移。随机权重 smoke 只证明工程通路。当前受控训练初始化、更新步数与 GPU 成本尚未确定；不得提前填入已训练结论。

## 数据契约

显式样本 ID 配对；不允许独立排序后 zip。manifest 包含来源、原 split、项目 split、scene_id、input/GT 相对路径、文件及像素哈希、尺寸、模式。验证解码、大小、孤儿文件、重复 clean、跨 split 重复；原始图片只读。发现泄漏或坏文件应中止正式划分并记录。

开发样本只能来自开发划分。诊断先用 1–4 张，扩大之前测成本。测试图不用于构造代理阈值、停止条件或开发可视化筛选。

## 推理和指标

- RGB uint8 解码，除以 255 得 FP32。右/下反射填充到 8 的倍数；反射条件不满足的极小图采用 replicate，并在元数据记录。原尺寸裁回后 clamp 到 [0,1]，PNG 使用 numpy round-to-even 转 uint8（对应官方 img_as_ubyte 路径）。
- `official_y8`：预测 PNG 与 GT 的 uint8 RGB 先按 MATLAB uint8 rgb2ycbcr 系数得到四舍五入 Y，PSNR 峰值 255，SSIM 使用 11×11、sigma=1.5 Gaussian、valid 边界、总体协方差，C1=(.01×255)^2，C2=(.03×255)^2；不裁边。
- `project_rgb_float`：裁回并 clamp 的连续 RGB，峰值 1 的 MSE/PSNR，RGB 每通道 SSIM 后平均；干预变化使用连续 MSE。
- 两种指标分开，不混成论文官方数值。逐图计算后平均，完整记录无限 PSNR。无 MATLAB/作者固定输出时，官方指标标为 Python 移植、尚未完全交叉核验。
- 不分块，不 resize；以后若因资源改成分块须记录为不同协议。
- checkpoint 使用 CPU map_location、weights_only、默认 `params` 字段和 strict=True；完整记录 missing/unexpected/shape mismatch，不静默修复键名。

## 诊断与后续门槛

只读抓取检查必须与原输出一致。记录 L、softmax A0、ReLU²、GELU 调制分支、scale/shift、带符号 B 和 V；只保存选中层，默认汇总到 CPU，无计算图。

h=mean_query(A0)，u=mean_query(abs(B))×RMS_spatial(V)，a=RMS_spatial(V)。B 非概率，集中性用归一化绝对量。删除 B 键列与 V 对应行只是数学等价检查。rho=1、r=1 恢复原输出；固定预算使用 k=max(1,ceil(rho*c))。

可信权重与开发数据就绪后才做贡献诊断；批量干预、训练、GPU 效率实验等用户切换 GPU 后执行。随机模型不可支持机制结论。训练对照需相同初始化、数据、有效 batch 和追加更新数。正式测试前冻结方法；负结果完整记录。
