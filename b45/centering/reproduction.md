# B45.15j · 从单次调用到独立复算

[主报告](README.md) · [开发](development.md) · [成像、阈值和条件预测清单](bound.json) · [完整结果](results.json)

## 最小例子

只需 Python 与 NumPy。本轮运行环境为 Python 3.12.14、NumPy 2.5.5。将 [sampler.py](sampler.py) 与 [prefix.npz](prefix.npz) 放在同一目录。运行下列命令，或在 Python 里调用 `sampler.decide(**packet)`。

```sh
python -I sampler.py prefix.npz
python -I sampler.py prefix.npz --policy fisher16
python -I sampler.py prefix.npz --policy paired16
python -I sampler.py prefix.npz --policy point16
```

| NPZ 字段 | 规格 |
|---|---|
| `gray` | 严格五对图，形状 (5,2,120,160)，uint8，时刻、相机、行、列 |
| `hom` | 两个 3 × 3 单应矩阵，从平面坐标映到像素 |
| `width` | 五项曝光时长，单位秒，本轮范围 0.020 至 0.022 |
| `polarity` | 五项 ±1 指令，相机顺序与归档一致 |
| `times` | −1、−0.75、−0.5、−0.25、0 秒 |

输入为无标记双圆盘的模拟历史。输出含策略名、A 或 B、实数评分、截止点和三次补拍时刻。CLI 拒绝额外字段，主函数检查输入形状、时刻、曝光和成像支持。它没有识别任意不兼容场景的能力。四个线性头共用同一个图像测量器，每头 16 个系数和一个阈值。端到端计算还包括按主轴分割、像素映射和轮廓拟合。

## 已发布档案的只读核对

以下从仓库根目录运行，保持断言开启。无需下载外部图像。用单线程数值库复核。导出和表格脚本在命令所示的默认模式下核对现有文件，文件缺失时表格脚本可补建。

```sh
python b4515j_calcheck.py
python b4515j_review.py
python -I b4515j_flat.py
python b4515j_tables.py
python -I b4515j_export.py
python -I b4515j_runtime.py
python -m unittest test_b4515j_runtime
```

- [开发核对](../../b4515j_calcheck.py)检验五套特征的 20 个估计器、61 个截止点和三次开发组选择。复用[上一轮的开发档案](../onset/dev)，不要用新样本调整权重。
- [统计复核](../../b4515j_review.py)从归档测量与候选路径出发，逐项核对时间、相机、条件答复、选中动作、候选保留、错认分解、胜负、精确检验、重采样和预设结论。末行应确认 3,836,160 个条件答案、12 项风险核对、36 项主要和 172 项均匀曝光比较。[补充统计](../../b4515j_flat.py)与[表格](../../b4515j_tables.py)也分别重核。
- [单次输入导出](../../b4515j_export.py)从 [B45.14 测量](../../b4514_evidence.py)和[新轮廓测量](../../b4515j_edge.py)生成单文件，核对冻结系数和公开示例。`--write` 仅供副本重建。示例取第一组放行 F 工况第一个世界的前五对图。
- [调用检查](../../b4515j_runtime.py)只把第一世界的五对图和允许的元数据送入接收函数。两世界的前缀已核对相同。每工况 720 条，共 2,880 条。用冻结批量特征和四种选择核对。预热 20 次后对默认策略逐条计时，含输入检查、图像计算、阈值判定和返回，不含文件、解包与复核。记录为墙钟耗时。复算时不要求速度与[首次记录](runtime.json)相同。测试仅在本机 CPU 执行。

## 成像与路径的第二实现

完整仓库中沿用本项目 OpenCV、MuJoCo 和 Pillow 环境。下面是比统计核对更慢的两个步骤。工程测试共 233 项通过，其中 10 项事前设计检查、6 项单条调用检查为本轮新增。

```sh
python b4515j_verify.py optics
python b4515j_verify.py paths
python -m unittest discover -s . -p "test_b45*.py"
```

[第二实现](../../b4515j_verify.py)从物理参数、位姿、成像扰动与标定重算[开发](dev)和[评估](bank)图像。6,400 张原开发图、1,280 张均匀开发入口、126,720 张评估图和 5,760 张均匀评估入口，共 140,160 张、2,691,072,000 个灰度值全部相同。独立核算的轮廓中心最大差小于 $8.3\times10^{-16}$，轮廓读数小于 $4.8\times10^{-13}$。[成像记录](optical.json)和[路径记录](replay.json)分别保存。共核对 17,280 份反事实输入、414,720 条路径和 518,400 个基础条件答案。其余组合由统计复核检查。第二实现属于同一项目，仍需外部独立复现。

## 数据字段和统计单位

[设计](design.npz)的 `seed` 与 `keep` 为全体组号和放行位。每个工况有 18 片，每片 40 组，沿用[前期稀疏图像格式](../sampling/reproduction.md)。两世界各有 11 个备选时刻，逐次调用只使用选定时间表。均匀版本另存一对入口图。工况或真实位姿可以用于推断正确答案，防止泄漏依赖接口、测试、分离处理和提交顺序。标签没有交给第三方盲管。

例如 [F 预测](F_potential.npz) 与 [F 真值](F_labels.npz)。前者的 `features` 为[原 13 列](../onset/reproduction.md)，`extra` 为 8 个轮廓速率。`choices` 和 `symmetric` 各 62 列，分别在原图和替换入口上直接应用同一策略，`uniform` 为另拟合的 43 列。N/A/B 对应 0/1/2。已知工况的诊断时刻仅评分时加入。`policies` 各轴为组、时间表、世界、111 种解码器、准确或反报。`truth` 与 `true_paths` 对应强制身份和物理路径。

| 表 | 数据行数 | 读法 |
|---|---:|---|
| [组级](groups.csv) | 2,880 | 每组 4 行，跨工况同组配对。每个错认数合并了两个世界。 |
| [配对中点](midpoints.csv) | 220 | 44 个拟合分数，开发组及两种成像放行前后。 |
| [选时](timing.csv) | 756 | 两份名单、六个工况口径、63 个含诊断的时刻选择。 |
| [解码](decoders.csv) | 5,292 | 七种主要解码器，两种状态误差率。全部模型见完整结果。 |
| [主检验](contrasts.csv) | 36 | 第 27 至 32 项是选时，其余是身份。正差代表候选少错。 |
| [均匀曝光](flat.csv) | 172 | 每个同组差值除以 2，分别求均值和同时单侧下界。 |

## 全流程重建

在[拟合前提交](https://github.com/2471946656-crypto/OccLoop/tree/3140194bdd2a058716adc635f036ea92e2d399fd/b45/centering)的完整副本运行，不覆盖当前档案。后续统计和独立核对需使用最终版本的审核脚本。压缩库和数值环境差异可能改变摘要，优先以已公开字节复核。

```sh
python b4515j_bank.py design
python b4515j_bank.py develop
python b4515j_bank.py freeze f1879197e56629869f82eb5dba4a840a724c6f82b8b0418a2452dfb30e592053
python b4515j_score.py
```

- [校准](calibration.json) SHA-256 为 `f1879197e56629869f82eb5dba4a840a724c6f82b8b0418a2452dfb30e592053`。
- [评分前清单](bound.json) SHA-256 为 `8107d4bca3e37ff12cba8d3a30e08db25c3c7c84c7136ef8cd3477450404f9f1`。
- [评分](results.json) SHA-256 为 `35487c53df0c503b742c53dce45ae6cc8f52b8bafe9c163d7f8149c80cfb5a59`。
