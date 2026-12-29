# B45.15k · 复算和数据说明

[主报告](README.md) · [方法边界](method.md) · [设计](design.npz) · [冻结预测清单](bound.json) · [首次评分](results.json)

## 从发布数据核对

从仓库根目录运行，保留断言与文件原始字节。统计、表格和页面导出依赖 Python 与 NumPy，单个角差计算只需 Python 标准库。最后一项为 Node.js 的离线页面测试。所有输入都在仓库，不需要联网获取相机数据。

```sh
python b4515k_calcheck.py
python b4515k_review.py
python b4515k_tables.py
python b4515k_attribute.py
python -I b4515k_view.py
python -I b4515k_scalar.py
node b45/registration/check_view.cjs
```

- [开发参数复算](../../b4515k_calcheck.py)用 320 个开发组的两个不同相位，直接解带约束方程得到历史估计权重，核对 17 项的类别均值和共享协方差。状态条件核算用完整协方差、Cholesky 与对数行列式。
- [统计复核](../../b4515k_review.py)对两套相机图像重新检查前缀配对、相反身份的同图时刻、历史与入口的四种组合。用冻结的视觉读数检查各调度器，再独立重算全部 17,049,600 个条件身份答案、实际调用、候选集、概率指标、48 个风险条件和 88 项按工件组配对检验。
- [表格](../../b4515k_tables.py)按归档的条件回答与选时直接重建。有文件时检查逐字节一致。首次生成需存在评分档案。[页面](../../b4515k_view.py)默认检查发布页和数据相符，`--write` 供重建副本使用。[页面测试](check_view.cjs)直接运行页面程序，核对所有 240 组设置、40 对相机图及四种状态的显示，并交叉核对计数。可直接下载 [view.html](view.html) 离线查看。
- [事后分析](../../b4515k_attribute.py)只在已公布结果上替换三个决策输入，重新检查两个实际端点和六种替换顺序。详见[方案](attribution-plan.md)、[192 个组合](corners.csv)和[72 个分解项](attribution.csv)。
- [单角差分析](scalar.md)在结果之外给出推导。脚本用有理数计算矩、给出误差界，再独立做二维数值积分检查数量级。它不读取评估文件。

## 样本、图像和变量

[设计文件](design.npz)含 `seed`、`keep`、`beta`、标称标定、时间、索引及积分时刻。每组只有一个放行位。`beta` 是以弧度表示的有符号相对偏转，存储在模拟器侧。建模时只用[旧开发组](../onset/dev)的前五对图、相机参数和早晚标签。E、D 各 320 条的[开发读数](development.npz)依次排列。拟合时两个相位每条按 1/640 加权，详情见[修正记录](correction.md)。

[评估图](bank)含 4 种运动和成像组合，每种 20 片，每片 40 个组。文件含物理轨迹及两套稀疏图。`counts` 为 (40,2,11,2)，从左到右是工件组、相反世界、备选时刻和相机。按 C 序将 `index` 和 `pixels` 按非零数分段，线性索引为 $160y+x$。带 `shift_` 前缀的三个数组保存同一场景改变相机位置后重新渲染的图。C 全部使用标称图，S 全部用偏转图，J 取标称的前四对与偏转的入口及以后，R 反过来。`hom` 始终标称。仿真位姿和参数能泄露标签，实际输入由函数接口、测试和公开先后次序约束。没有第三方盲管。

以 [FS 预测](FS_potential.npz) 和 [FS 真值](FS_labels.npz) 为例。F 是常规早拍，S 是持续偏转。D 为晚拍，FT 与 DT 为四项同时改变的退化成像。`diff` 为 5 × 16 个角差，`lag` 为带符号的秒数，`b` 为历史轴角斜率，`meter` 为原先拟合的入口角速率。`offset` 依次是均值、中位数、单通道和估计权重校正量。`state_prob` 顺序为 C、S、J、R。`margins` 最后四列为混合、单协方差、去偏差历史、只允许持续状态的晚拍对数优势。`choices` 的 0/1/2 表示 N/A/B，`policies` 各轴依次为组、时间表、相反世界、身份判定方法和回答位。`original` 用于核对旧的固定对照。评分才将 `diagnostic` 三列与普通选择相接，不传给调度器。`truth` 和 `true_paths` 给定真实出口身份及正确路径。

| 文件 | 数据行 | 解释 |
|---|---:|---|
| [逐组](groups.csv) | 12,800 | 每组 16 行，每行两个世界。展示主要调度器、偏差、四种状态概率和错认数。 |
| [选时与解码](timing.csv) | 1,596 | 两份名单 × 两种成像 × 七种工况口径 × 19 种选时 × 三个解码器。 |
| [概率](confidence.csv) | 112 | 四种概率模型的对数损失和 Brier 分数。`mix_` 开头的列均为四状态主模型的诊断，按调度器重复显示。 |
| [变化](change.csv) | 4 | 将 J/R 视为变化，C/S 视为稳定的 AUROC 和两个条件均值。 |
| [物理筛选](retention.csv) | 96 | 全体和放行名单下逐一核对所有 48 个条件。 |
| [配对检验](contrasts.csv) | 88 | 正差代表左侧少错。置信区间以组为单位，是描述性区间。 |

## 成像与运动约束的第二实现

完整仓库中保留项目的 OpenCV、MuJoCo 和 Pillow 环境。本机以 Python 3.12.14、NumPy 2.5.5 和单线程数值库运行，使用 CPU。下面两项比只读统计复核慢。

```sh
python b4515k_verify.py optics
python b4515k_verify.py paths
python -m unittest test_b4515k
python -m unittest discover -s . -p "test_b45*.py"
```

[第二实现](../../b4515k_verify.py)复算了 6,400 张开发图和 281,600 张评估图，共 5,529,600,000 个灰度值，全部一致。重新计算 1,126,400 个边缘中心，核对 12,800 条前缀。角差最大偏离小于 $3.0\times10^{-15}$ 弧度，入口角速率偏离小于 $1.75\times10^{-13}$ 弧度每秒。详见[成像记录](optical.json)。

[路径记录](replay.json)合计 76,800 份九对图输入，1,843,200 条候选路径和 2,304,000 个基础条件答案。重建的中心和速度读数最大偏离分别低于 $1.12\times10^{-16}$ 和 $2.78\times10^{-13}$。这些输入包含反事实时间表和两条相反路径，统计单元仍是 800 个工件组。工程测试 247 项通过。上述复核有独立计算步骤，与生成过程共用部分项目依赖，尚无外部团队复现。

## 从轨迹生成

仅在[拟合前修正版本](https://github.com/2471946656-crypto/OccLoop/tree/5541bacec6d5e383d12c9a301f331a107218ec01/b45/registration)的独立副本上执行，不覆盖已发布数据。校准后必须与冻结清单匹配。因压缩版本或数值实现导致字节变化时，优先按照前述方法核验原始档案。原始评分程序拒绝覆盖已有结果。表格及两种复算需要用最终版本的脚本。

```sh
python b4515k_bank.py design
python b4515k_bank.py develop
python b4515k_bank.py freeze dad3e690ff18c8ad12defe3ccf287c0960158906f4f99edf46973d6c7fe59248
python b4515k_score.py
```

- [冻结校准](calibration.json) SHA-256 为 `dad3e690ff18c8ad12defe3ccf287c0960158906f4f99edf46973d6c7fe59248`。
- [评分前图像和条件答案](bound.json) SHA-256 为 `a4245efa39af7b8a7b14f54158ef447d14c86c2e67f3ca0d462220c53695ae3f`。
- [首次评分](results.json) SHA-256 为 `5e6b6828c8b50363292a2f268fee71a247f55ee1305e0daf7318fde0d845a88c`。
