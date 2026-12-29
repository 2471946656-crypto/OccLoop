# B45.15i · 从锁定文件独立复算

[主报告](README.md) · [提取规则与方程](method.md) · [生成前锁定](freeze.md) · [开发数据与参数](development.md) · [输入清单](bound.json) · [主要评分](results.json) · [补充评分](extension.json)

## 只读步骤

从仓库根目录运行，使用原始字节、保留断言。第一组依赖 Python、NumPy，网页检查另需 Node.js。保留 `b45/onset`、`b45/value/model.json`、`b45/gain/model.json`、根目录 `b4515[d-h]_review.py` 与本轮脚本。无需重新拟合、重新评分或下载外部图像。

```sh
python -I b4515i_calcheck.py
python b4515i_review.py
python -I b4515i_extension.py
python b4515i_tables.py
python b4515i_plot.py
node b45/onset/check_plot.cjs
```

- [开发复核](../../b4515i_calcheck.py)从 320 对开发历史的测量独立核对固定参数的一阶最优条件、全部 26 项阈值及基线选择。开发图像的像素重建见下。
- [统计复核](../../b4515i_review.py)以归档的测量和路径表为起点，检查同图、真实位置配对、历史方向和位置外推，核对每种策略的两个条件回答、实际选择、放行名单、候选保留、配对差值、频率检验、区间及两套多重性判据。末行应确认 5,754,240 个条件预测、18 项候选检查、24 项主要及 26 项补充比较。
- [补充检验](../../b4515i_extension.py)、[CSV 导出](../../b4515i_tables.py)检查已有文件，文件缺失才首次写入。[图表导出](../../b4515i_plot.py)默认核对页面的全部数据和字节。`--write` 仅用于重建副本。[页面测试](check_plot.cjs)直接运行嵌入的 JavaScript，核对所有 40 种选项组合与归档数据，并测试组切换、点选和键盘操作。

## 记录与分母

[设计](design.npz)中 `development_seed` 指定开发组，`seed` 和 `keep` 指定评估组和放行名单。[开发图](dev)共八片，每片两类、40 组、五个时刻、两台相机，另含参数、标定和成像扰动。[开发测量](development.npz)中 `x` 的三个轴为工况 E、D，工件组，以及 13 个观测量。

[评估图](bank)六工况各 18 片，沿用[上轮稀疏图像格式](../sampling/reproduction.md)。每组共储存 44 张图，即两世界、11 个候选时刻和两相机的交叉。`flat` 另存一个入口均匀曝光的相机对，两世界共用。每次调用只传已选择表内的九对图，决策历史入口处使用五对。额外均匀曝光仅供单独计算选时消融。物理参数可用于反推标签，防止输入泄露依靠接口限制、测试、计算分离与公开先后顺序。没有第三方保管盲测标签。

[预测](F_potential.npz)中的 `features` 和 `flat_features` 均为每组 13 列，按顺序是拟合角速率、八个传统值、中位数、末段割线、历史斜率和入口外推残差。`choices`、`symmetric`、`inverted` 指定 42 项策略分别在原输入、均匀入口、光学读数符号反转下的选时，N/A/B 依次为 0/1/2。条件已知的 `oracle` 在评分时才加入。`policies` 依次按组、表、世界、解码器和回复位排列。`address` 为选定表内入口后四个时刻的零起始编号。`cuts` 的低两位用于原候选检查。对照[真值](F_labels.npz)的 `truth` 和 `true_paths` 可复算误排。不同回复只用于积分，主结果索引 0。

| 表 | 行数 | 如何使用 |
|---|---:|---|
| [组级结果](groups.csv) | 4,320 | 一组对应六行，每行两世界。只按组号配对统计。 |
| [匹配诊断](matched.csv) | 234 | 26 项拟合策略在开发及评估四合并条件放行前后。中点标准差仅可在同尺度内解释。 |
| [选时分解](timing.csv) | 860 | 两份名单 × 10 个口径 × 43 种选时。未命中和有差异仍错分开计。 |
| [七种解码](decoders.csv) | 6,020 | 主要解码对照和 5% 独立报反下的期望错认率。完整 111 种在原始结果中。 |
| [检验](contrasts.csv) | 50 | 正差为候选少错。20、21、40、41 是选时失误，分母 1,296。其余为错认，分母 2,592。 |

## 从轨迹到预测

在包含早期依赖、B45.14 测量器、对照与设计的完整副本中运行。本机为 Python 3.12，单线程数值库和 CPU，沿用 NumPy、OpenCV、MuJoCo 与 Pillow 环境。

```sh
python b4515i_verify.py optics
python b4515i_verify.py paths
python -m unittest test_b4515i
python -m unittest discover -s . -p "test_b45*.py"
```

[独立实现](../../b4515i_verify.py)按实际位置、标定、成像参数及随机种子重建开发组 6,400 张、评估组 190,080 张与均匀入口 8,640 张，共 205,120 张、3,938,304,000 个灰度值，与存档逐像素相同。[入口复核](optical.json)的特征最大差小于 $1.8\times10^{-13}$。[轨迹复核](replay.json)用另一种测量实现核算 25,920 份反事实输入，重查 622,080 条路径和 777,600 个基础条件答案。圆心与角速率的最大绝对差分别小于 $1.3\times10^{-16}$ 和 $2.0\times10^{-13}$。全套 B45 工程测试 217 项通过。独立实现仍属于同一项目，未获得外部团队复现。

## 完整重建与摘要

使用[开发前版本](https://github.com/2471946656-crypto/OccLoop/tree/4a2a8eb96615774dc99919e491d82240c2670810/b45/onset)的独立完整副本，不覆盖当前档案。按顺序运行下列命令。校准结果必须和锁定摘要一致才能复现本次相机和预测档案。若平台或压缩库导致摘要改变，优先从已发布的输入运行上面的只读核对。重建图表和审计另需使用最终提交内的脚本和模板。

```sh
python b4515i_bank.py design
python b4515i_bank.py develop
python b4515i_bank.py freeze a411fc5429297a3a548cd260cd419d4c2b38e18bb82760c77aca6dd9c12892a5
python b4515i_score.py
```

- 评分前清单 SHA-256 为 `61987765eae34c967b67c35d903d9c50c31f9a2eaa99681ec20008f1be83c399`。
- 首次评分 SHA-256 为 `65410d924578c754cf7e83e61a22e167d2cbf311626961bdcf327593b9f18538`。
- 补充结果 SHA-256 为 `bab3fe145d0c8e9d7f4e3122214b990cd853791ddc38a1c5911642ed1651c9fd`。
