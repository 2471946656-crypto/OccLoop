# B45.15d · 复算与数据字典

[研究报告](README.md) · [事前登记](plan.md) · [生成前锁定](freeze.md) · [训练完成时的锁定](fitted.md) · [失误分解](mechanism.md)

## 用公开文件只读复算

从仓库根目录执行，保持断言开启。只需要 `b45/gain` 原样目录和下面三个脚本。前两个使用 NumPy，第三个只用 Python 标准库。Python 3.10 或以上，建议使用下文记录的环境，不要改动 JSON 的换行或编码。第一条命令会核对所有图像分片的散列，不做渲染或训练。默认三条命令均不写文件。

```sh
python -I b4515d_review.py
python -I b4515d_decompose.py
python -I b4515d_display.py
```

- [独立复算](../../b4515d_review.py)核对 [results.json](results.json) 的首次评分 SHA-256 `9c2ced95de5fa7fd27a41b6c5c88fd2909a6cc47b4aa162b509ab088aa07dbb7`。按 [fit/bound.json](fit/bound.json)、[test/bound.json](test/bound.json)、[模型](model.json)和评分索引核对共 71 个清单条目，含共享文件重复校验。按每一行的公共地址和掩码重新计算状态位，重构 35 项特征、拟合目标和输出，复算逐工况错误数、三分类概率分数、各项保护、十二个符号检验和成组重采样区间。不导入训练或评分模块。
- 预期最大拟合梯度绝对值约为 `4.05e-11`，预测概率最大绝对差约为 `4.44e-16`。候选检查为 `45504 3934 41570 49904`，依次是总数、正确唯一、双解、保留的相容路径。主比较 `gate`、`static`、`mixed` 为 `13.991609`、`12.979962`、`12.506691`（百分数）。程序应显示 `Replace: False`。
- [分解复算](../../b4515d_decompose.py)读取已发布的条件表和标签，复算两项正交损失、采信分歧、组内赢输幅度、正确与相反回复下的误伤、互补世界的概率下界及 640 行 CSV。预期两类镜像各有 3,456 对，Q 有 237 对放弃正向映射、65 对放弃反向映射。首版事后分解曾将 NumPy 掩码与末轴整数放在一次索引里，使六个掩码与组的轴交换。成对一致性断言阻止了导出。修正为先取末轴再筛选掩码，并加入形状检查和[人工例回归测试](../../test_b4515d_decompose.py)。问题仅涉及事后脚本，未改动模型、预测、标签或首次评分。
- [页面生成器](../../b4515d_display.py)从已冻结的统计与分解文件构建页面，默认核对 [离线 HTML](diagnostic.html) 是否逐字一致。下载 HTML 后直接打开，无外部依赖。共 18 种视图，分别展示两种合并口径和十六个运动族与反序次数的组合。每个视图可展开全部 20 种方法。已用本机无界面浏览器逐项检查下拉菜单、快捷按钮、数值和窄屏布局。
- 要写出展示文件，可在副本执行 `python -I b4515d_decompose.py --write` 和 `python -I b4515d_display.py --write`，后者需要 [模板](diagnostic.tmpl)。这些命令仅生成分解、CSV 和页面，不更改原评分。

## 数据在哪里

| 文件 | 内容 |
|---|---|
| [design.npz](design.npz) | 前缀 `fit_T_` 至 `test_L_`。`seed` 工件组号，`keep` 放行名单，`slot` 生成位置异常的索引，`patterns` 执行反序掩码。四位由低到高对应 0.75、1、1.25、2 秒。T、Q 用 0 至 15，其他用 0、1、2、4、8。|
| [训练图像](fit/bank)和[测试图像](test/bank) | 每片 80 组。`counts` 的五轴是组、曝光执行版本、世界、窗口、相机。按此顺序串接非零像素的行优先下标 `index` 和灰度 `pixels`。每张图 120 行、160 列。一个掩码只取每个窗口一个版本的双目图，前五个窗口两版本相同。标定 `hom`、跨度 `width`、指令 `polarity` 对预测可用。轨迹、实际运动、位置故障只供生成、监督或复核。|
| [测试条件表举例](test/Q_potential.npz) | 前三轴为组、掩码序号、世界。`address` 是取值 0 到 3 的查询地址。`reading` 为九窗口、每窗九种角速率。`center` 为测得的圆心。`signs` 为两个出口的局部方向意见。`cuts` 存 24 条路径各自的筛选位，低两位皆零说明通过。`mask` 为出口集合，1 仅原序、2 仅交换、3 两者皆可，与反序掩码无关。|
| 条件预测和采信 | `potential` 是原 15 种策略，`gated` 是新增 5 种策略。最后两轴为方法、**回复值 0 和 1**。`routes` 为 13 个单路径对照的路径索引。`forecast` 末两轴为完整模型、去分支、仅分支、常数四种预测器和纠错、误伤、保持不变三类。`admit` 顺序为 `gate, static, branches, responsive, mixed`，独立于实际答复。训练表没有拟合后才产生的字段。|
| [训练标签举例](fit/T_labels.npz)和[测试标签举例](test/Q_labels.npz) | `truth` 为出口，`reply` 为实际状态，`physical` 为查询窗口真实局部运动符号，`true_paths` 为真值相容路径，`intended` 还要求跳过实际异常位置。测试 `decisions` 按 `results.json` 的 `methods` 顺序先新增五种再原十五种，末轴为**准确回复、报反回复**。这和按回复值顺序存储的条件表不同。|
| [results.json](results.json) | `primary` 为放行 Q、L，`secondary` 为放行 T、R、J，`unfiltered` 为筛选前 Q、L。`scores` 保存两种名单下的各层数据。`units20`、`corrected20`、`added20` 除以 20 为 5% 误码率下的期望错认、纠错与误伤计数。单项方法相对原 DP，`contrasts` 的两两比较以完整模型相对指定对照计算。|
| [decomposition.json](decomposition.json) | `parts` 含改判及净收益损失分量。`only_gate`、`only_static` 为两个模型决策不同的子集，`predicted` 始终使用完整模型的概率。`branches` 中 `accepted`、`declined`、`ineligible` 依次表示采信、有资格却不采信、回复不会改变出口。错误数数组按回复准确、报反排列。`mirror_pairs` 只在双反序层有效。|
| [errors.csv](errors.csv) | 十六层、两种名单、二十种方法。`adopted` 只对五种明确带采信决策的策略有值。`fix_vs_ignore_q5`、`harm_vs_ignore_q5` 相对原 DP。最后六列是记录误码率 0%、1%、5%、10%、25%、50% 下的期望错认百分数。|

主比较中，同一组各掩码和世界的权重总和为 72。T、Q 按反序次数从零到四的每份权重为 12、3、2、0、0。R、J、L 为 36、9。评分表 `selected` 与 `predicted_selected` 储存以全部质量为分母的贡献。要得到只在采信样本内的发生率，须再除以 `admitted.gate / mass`。各层原始数据不加权。

## 从图像复核动态规划

在含历史源文件和 `b45/arrow` 冻结测量器的完整副本执行。头两条会写入复核结果。Windows x64、Python 3.12.14、NumPy 2.5.5，BLAS 与 OpenMP 各一线程。历史模块的传递依赖包括 opencv-python-headless 4.11.0.86、MuJoCo 4.2.0、Pillow 13.0.0。只用了 CPU。

```sh
python b4515d_verify.py images
python b4515d_verify.py decisions
python -m unittest test_b4515d test_b4515d_decompose
python -m unittest discover -s . -p "test_b45*.py"
```

[独立检查](../../b4515d_verify.py)复用先前的[轨迹与积分复核](../../b4515_images.py)和[动态规划参考代码](../../b4515c_verify.py)。重新投影两相机，利用灰度总量和有符号时间一阶矩计算曝光反序。再从灰度重新提取位置和速率，数值核对通过后以存档双精度测量重算物理筛选、回复位、路径排序和身份。[图像结果](images.json)和[条件路径结果](decisions.json)记录如下。

| 检查内容 | 拟合组 | 测试组 |
|---|---:|---:|
| 存档图像，含反事实版本 | 46,080 | 161,280 |
| 灰度逐项核对 | 884,736,000 | 3,096,576,000 |
| 互补世界同图对，所有掩码、全部组 | 5,120 | 20,480 |
| 条件输入 | 13,440 | 50,560 |
| 原 15 种策略的两种条件身份 | 403,200 | 1,516,800 |
| 原 13 种单路径策略的两种条件路径 | 349,440 | 1,314,560 |

灰度、地址、物理筛选、原策略的路径与身份无差异。两部分合计圆心最大绝对差约 $1.67\times10^{-16}$，速率最大绝对差小于 $1.99\times10^{-13}$。另由 NumPy 只读程序重建测试新增五种策略的 505,600 个条件身份，均一致。首批九项工程测试和六项事后分解测试均纳入全套 174 项，全部通过。这里独立指同一研究环境下另一套实现，未经过外部团队复现。

## 从种子重建

只在新的工作副本中从空的 `b45/gain` 输出目录开始。保留历史根目录 Python 模块、`b45/arrow` 的 `model.json`、`ties.json`、[历史设计清单](../../b4515c_grid.py)中的十三个 `design.npz` 和 `b45/local/design.npz`。沿用默认目录，依次运行。若检测到已有的拟合、条件表清单或首次评分，相关命令会停止以免覆盖。

```sh
python b4515d_bank.py design
python b4515d_bank.py fit
python b4515d_fit.py
python b4515d_bank.py test
python b4515d_score.py
```

[分组和采集](../../b4515d_bank.py)、[训练](../../b4515d_fit.py)、[回复前预测](../../b4515d_policy.py)和[评分](../../b4515d_score.py)的代码均在首批拟合图像生成前锁定。原始图像分片为复核而包含物理真值，输出锁定发生在测试评分接入这些字段之前，属于代码与提交顺序隔离。它不具备由外部机构保密标签的条件。不同数值库或压缩环境可能改变重新生成的文件散列。需要验证发布结果时应保留原始字节，采用上面的只读命令。
