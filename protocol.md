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

## v0.3 GPU恢复与正式基线（2026-10-30）

用户明确更换到可用GPU实例，解除CPU限制。RTX A4000 16GiB、torch2.3.0+cu121、CUDA12.1；数据和交接SHA256全部匹配。原始计划的CPU限制为切换前状态，后续按本记录执行已授权GPU工作。

首次30步v1探针使用cuDNN默认TF32允许策略。随后的训练后权重CPU/GPU回归最大差0.0023349，故保存v1历史，不用该checkpoint启动正式基线；v2配置显式关闭matmul/cuDNN TF32，保持参数及算子FP32。CPU/GPU最大差降至1.1921e-6，GPU capture精确身份和rho1 gather回归通过。cuDNN deterministic=False，独立GPU恢复更新参数最大差7.45e-9，随机状态与loss相同；不承诺GPU逐bit复现。

`configs/baseline_rain200l_v2.json`除精度后端显式记录外沿用v1训练日程和划分：random seed100、50000更新、batch2×4累积、patch128。重新从相同seed随机初始化完成v2的30步，正式基线仅从`runs/m3_gpu_probe_v2/latest.pth`继续剩余49970步，学习率不重置。v1/v2各自独立目录，不将两轮探针相加为正式训练步数。

v2短测中位步时约0.805秒，30图验证约8.499秒，训练峰值allocated约3.322GiB，含验证reserved约4.969GiB。50000更新+50次面板验证估算11.30小时，保存、最终dev全评测及长运行变化另计。预算按已准备的项目日程执行，非官方SPAD600000步复现。

长训练记录progress.json，best/latest/final按原规则保存；SIGTERM/SIGINT在完整优化更新边界保存latest，不将中断标为完成。监督进程记录PID/命令/日志/异常；完成训练后对选定best运行全180对dev的RGB连续与Y8指标CSV，并向Project_State追加阶段结果。训练中的1000/10000/25000/50000验证里程碑仅追加开发指标，不宣称机制或测试成功。

M4扩大诊断在受控best和训练曲线可审查后执行；不以30步或中断回归权重支撑研究结论。Rain200L封存测试未动。独立官方SPAD核验版本/来源与MATLAB交叉核验仍保留未完成状态。

## v0.4 受控基线审查与冻结M4（2026-10-31）

受控baseline v2完成50000更新，best49000、SHA256 `46b4ef422a2729af2ecb53fc8770afceff6894702fd457a894562712b7c5e72a`。全180对dev连续RGB PSNR/SSIM38.531625/0.986257；末5000步固定30图面板净增0.00602dB。检查更新连续、有限及事先选8图/开发最差图后进入冻结诊断，不声称完全收敛。最差图仅观察失败类型，不选超参。

M4执行配置`diagnostic_execution_v1.json`在干预前冻结，继承`diagnostic_followup_v1.json`。独立dev场景取最低雨ID，先8只检查仪器/成本，再全部30；3层head0删除25%，h/u/a top/bottom、5随机、5三档幅值匹配。最早decoder层预定做24个单键删除，不依据组效应选层。GT残差7x7平滑；固定stride8和4096bin从1620训练对估计p75/p95，绝不拟合dev/test；所有图像输入/GT按manifest逐图SHA复核。padding先于area多尺度对齐；可靠性只注入单层全head的raw Q/K，保留原V及全部空间输出。全1与空间常数均须恢复原路径。

补充雨/低残差/clean结构代理区域MSE。干预主指标clamp连续RGB MSE（float64累积）及导出PSNR，不计算干预SSIM，保留负效应。随机/打乱重复先在场景内平均，再做30场景配对bootstrap；点态95%区间只作探索，无多重比较校正。若oracle不优于原模型与空间打乱/随机，不据此训练复杂可靠性模块；即使阳性，也先第二head/其他雨版本确认。单seed与开发checkpoint选择限制须保留。官方SPAD完整对应/指标与最终测试仍独立待完成。

## v0.5 交接后修正轮实验设计记录（2026-11-13）

本轮局部诊断将clean场景作为独立实验单位，模式/方向/平移作为同场景重复观测；所有比较使用预先固定的场景配对bootstrap，不把重复前向计作新的独立样本。该实验设计与记录流程参考 Scientific Agent Skills 的实验设计规范：Kassis, Agarwal, He, Patel, & Brueckner, “Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents,” arXiv:2609.00065 (v2), https://doi.org/10.48550/arXiv.2609.00065。

## v0.6 E1冻结特征困难度probe协议（2026-11-16）

本轮只执行审计后指引的E1，不修改AST-v2 attention、不增加gate、不训练M5/M6。独立实验单位为30个clean开发场景；每个场景的6个雨版本是配对重复观测。训练数据仅使用Rain200L project_split=train（270个clean场景、1620对），开发评估仅使用预先冻结的30场景、180对；sealed_test不读取。

主假设H1：冻结AST-v2的decoder_level2输出特征能预测局部复原困难度，并在跨雨版本排序上超过输入残差proxy。竞争解释为输入proxy同样有效、常数或空间打乱控制不弱于probe，或probe只学习图像内容shortcut。不支持结果：feature probe未同时超过输入proxy和控制，或跨雨版本排序不稳定，则停止可靠性调制路线，交回审计转向输出/残差恢复或压缩分析。

固定执行设置：checkpoint为受控49k best；特征层固定为`decoder_level2`顺序模块输出（96通道，输入/2空间）；probe为单个1×1 Conv2d(96→1)+sigmoid，无BatchNorm/额外层；目标为冻结输出与GT的RGB绝对误差通道均值，2×2 area下采样后按固定`clip(error/0.25,0,1)`归一化。先用128个固定seed校准patch估计训练目标均值作为constant图，再以seed=20261116、patch=128、batch=4、500个AdamW更新训练probe（lr=1e-3，weight_decay=1e-4），每步重新采样训练对和位置，模型权重完全冻结。probe优化目标为目标图MSE；不按开发结果挑层、容量、步数或归一化。

开发比较固定为：输入残差proxy=`clip(mean(|input−frozen_output|)/0.25,0,1)`；feature probe；训练目标均值constant；空间打乱probe。打乱在probe原生feature网格上以固定seed做8×8非重叠块置换后上采样，保持均值/方差并保留块内低频平滑；报告置换前后均值、方差和邻域差。预测图不使用GT，GT只用于事后评分。

主要结果预声明：每个source在30场景上报告场景内Spearman、跨6雨版本场景内排名Spearman、top-20%困难区域命中率及固定10-bin calibration；场景级bootstrap仅用于区间，不把雨版本/像素/前向计作独立n。若feature probe没有同时超过input proxy与controls，或跨雨排序均值≤0.2/方向不稳定，则E1停止；否则仅建议进入E2注入位置比较，不在本轮接入任何gate。所有结果保留逐图、逐场景和checkpoint provenance。
