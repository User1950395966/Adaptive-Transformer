# M1 资源获取与 M2 真实样例验收（2026-10-29）

## 当前状态

M0 完成；M2 CPU 工程完成并通过真实权重/真实图验收；M1 **部分完成**。尚无完整 Rain200L 训练/开发划分或 AST-v2 对应 SPAD 测试集，因此 M3 可信基线、M4 机制诊断未完成。

## 已取得

1. AST-v2 固定提交：`62f56aacb6fcb3e7f6a8755b693fd5dea6097111`。
2. 作者 README 链接的第三方 Hugging Face 演示去雨权重，36,082,423 字节，SHA256 `985ab36de27fb7da6085d810f61b61261d088684c0e02b69e52bf099f0adeb6c`，与镜像 API 返回的 LFS 哈希一致。使用原 SPAD 结构和 `params` 字段 strict 加载，missing/unexpected/shape mismatch 均为零。**尚未与百度官方二进制比对，不称完整官方权重核验完成。**
3. NeRD-Rain 作者仓库中两对 Rain200L 原训练样例，共 4 个 PNG；按固定 Git tree 下载并核验 Git blob SHA1 及文件 SHA256。路径 `datasets/Rain200L_author_train_fixture/`，来源在 `manifests/rain200l_fixture_source.json`。

## 数据工具与验收

`verify_dataset.py` 显式 ID 配对、解码/尺寸核验、文件和 clean 像素哈希、重复 clean 场景归组、封存测试集、固定 seed 开发划分、可选外部场景映射。精确像素归组不能证明语义/裁剪无泄漏；完整数据取得后必须补场景身份与相似性审计。

`tests/test_dataset_contract.py` 7 项通过：确定性与隔离、孤儿文件拒绝、尺寸不一致拒绝、原 train/test 重复 clean 拒绝、不同雨版本归组、场景映射冲突拒绝、工程 fixture 标签。

现有两对图均解码成功，输入和 GT 尺寸一致，各有独立 clean 像素哈希。已查看雨图/GT/叠加/差异缩略图，未发现明显空间错位，差异主要呈雨纹；只有两个样例，不能推广至全量。所有样例均标为 `engineering_fixture`，**没有生成正式 dev，也没有下载或查看测试样例**。

两张图分别为 321×481、481×321，反射补齐右/下 7 像素，再恢复原尺寸。真实权重推理约 17.00 s 和 15.95 s（CPU，2 线程，包含预处理，非正式效率基准）。预测、输入/权重/输出哈希、padding 和时间在 `runs/m2_real_fixture/predictions/inference.json`。

两图 `official_y8` Python 移植的逐图平均约 PSNR 31.5879 dB、SSIM 0.923287，只用于工程管线验收，**不是全量 Rain200L 结果，不是受控基线，不用于方法/层/预算选择**；原 CSV 在 `runs/m2_real_fixture/evaluation/`。该指标仍缺 MATLAB/作者固定输出交叉核验。

## 下载阻塞与实际核验范围

- [DRSformer 作者仓库](https://github.com/cschenxiang/DRSformer) 的 Rain200L、SPA-Data 入口仍是百度分享链接。网页可达，但仅返回提取码页面；尝试公开提取码 verify API 均返回 `errno=2`，未得到文件列表或压缩包大小。该错误本身不能证明具体原因是登录、验证码或链接失效。
- [AST-v2 作者仓库](https://github.com/joshyZhou/ASTv2) 的 SPAD 权重百度链接同样未取得二进制。采用作者链接的 [第三方演示](https://huggingface.co/spaces/yssszzzzzzzzy/AStv2) 经 HF 镜像取得工程核验权重，并保留来源限制。
- [NeRD-Rain 作者仓库](https://github.com/cschenxiang/NeRD-Rain) 复用相同百度数据入口，其 Google Drive 链接属于模型/结果，未误当数据集下载。GitHub 仅公开两对训练样例。
- 原始 JORDER 数据页面 `https://www.icst.pku.edu.cn/struct/Projects/joint_rain_removal.html` 本次 HTTP 404；尝试的 JORDER GitHub 路径也未取得官方数据。HF 数据集名称检索 Rain200L 返回空列表，不代表不存在其他合法镜像。
- Hugging Face 官方域名本机超时，镜像的模型目录 API 和目标文件可达，部分其他 API 返回非 JSON 网页；只把经大小和哈希核验的文件作为下载成功。

原始响应与元数据在 `research_cache/execution_2026-10-29/`；下载清单 `manifests/download_inventory.json`。完整包体积未知，不做容量承诺。当前数据盘实际使用约 248 MiB，仍有约 50 GiB 可用。

## 下一阶段入口

取得完整 Rain200L 训练/测试包并放入 `downloads/` 后，先记录压缩包大小/SHA256和展开峰值，再解压到 `datasets/Rain200L/`，审计来源与场景，形成训练/开发/封存测试 manifest。正式场景审计与开发集就绪前，不运行机制统计或模块训练。

官方 SPAD 权重与 `real_test_1000` 的数据版本对应关系仍需核对；取得对应文件后再做 A 线核验。现有 CPU 模式可继续处理数据；GPU 切换时点仍是正式训练或批量干预，届时先短程测量显存和步时。
