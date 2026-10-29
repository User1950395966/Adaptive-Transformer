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

## v0.2 执行补充：手动上传后（2026-10-29）

- Rain200L 完整 1800/200 对已核验，clean 像素确定训练300场景×6雨版本；冻结为1620/180/200对，对应270/30/200个场景。manifest SHA256：`c966ffbbc273e23253527268c67d85115bedd2f03423935a64131ea60fa51214`。精确重复无跨集合，全图旋转/镜像 pHash 未发现候选，但无完整源场景元数据，仍保留任意裁剪/语义相关不确定性。
- 上传权重与先前第三方演示文件字节相同；仍记录手动上传来源，精确下载页面待补充。结构 strict 加载通过不代表完成论文评测复现。
- SPA-Data_6385 是6385对训练子集（256×256），不是全量638492对；test 包1000对512×512仅作为对应协议候选。确切下载出处与 AST-v2 real_test_1000.txt 逐图一致性未验证。无原场景/视频元数据，不为该训练子集随机拆开发集。
- M3 冻结模型核验只用预先固定的 SPAD 候选ID1、2，禁止拿该测试结果选方法。M4 CPU pilot固定 Rain200L dev最低数值ID的前两个独立场景13/20、decoder_level3.0.attn、head0、删除6/24键列，分数由未干预前向确定；5次普通随机及5次三档幅值分层随机。该pilot不是全量机制证据，不据此进入M5或选最终层/比例。
- 受控 Rain200L 训练入口已准备，配置 `configs/baseline_rain200l_v1.json`：random、seed100、L1、AdamW、128patch、batch2×4累积、FP32、clip0.01，拟定50000更新。GPU30步试跑和验证成本测量后再确认正式预算/调整配置版本；CPU32patch smoke不可外推训练成本。
- 训练 best 只按开发集中每场景最低雨ID的30图面板选择（固定选择在任何受控训练之前）。训练结束对 best 评测全部180 dev对。最终测试仍封存；各变体需要相同有效batch、增强、初始权重和更新预算。
- 环境新增 scikit-image 仅用于SSIM独立参照；requirements-cpu.txt 固定 NumPy1.26.4、SciPy1.14.1及tifffile2024.8.30，避免依赖解析将torch2.3环境升至不兼容NumPy2。最终environment.lock随验收保存。
