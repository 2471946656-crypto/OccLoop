# B45.19d · 从公开图像、回答和组级数据复算

[主报告](README.md) · [预登记](plan.md) · [方法](method.md) · [误差分解](diagnosis.md)

## 只取三个文件

从同一个版本取[核对程序](../../../b4519d_quick.py)、[组级数组](groups.npz)和[26 项配对结果](contrasts.csv)，放在同一空目录，进入该目录执行

```sh
python -B b4519d_quick.py .
```

三文件共 876,885 字节，已用隔离的 Python 环境复核。需要 Python 和 NumPy。程序核验摘要，重建 80 组编号、放行名单、反序位置、中停分配和 26 个组级差值向量，检查符号检验、20,000 次组自助法和通过条件。末尾加 `--write` 会创建或核对[逐组表](primary.csv)。三文件复算无法独立验证原图与模型的对应关系。

## 什么在评分前已经确定

1. [985da45](https://github.com/zhegu-sky/OccLoop/commit/985da4511e5971918da882e3e0243a6605066602) 发布样本、运动、光学估计、消融、26 项比较和通过条件。
2. [eb63e73](https://github.com/zhegu-sky/OccLoop/commit/eb63e730c1b55d7219e79d18c53ca98002944cb2) 只用历史 fit 拟合[光学参数](weights.json)，发布[特征](../../../b4519d_features.py)、[拟合](../../../b4519d_fit.py)、[仿真](../../../b4519d_motion.py)、[读出](../../../b4519d_policy.py)、[在线接口](../../../b4519d_live.py)、[封存](../../../b4519d_design.py)、[评分](../../../b4519d_score.py)与[构造测试](../../../test_b4519d_joint.py)。在新样本生成前完成远端核对。
3. [7a37698](https://github.com/zhegu-sky/OccLoop/commit/7a37698c7a2d05e9537015c382704befc65f04a1) 发布名单、仿真图像、所有时钟和条件回答。从另一检出逐字节核验 50 个文件，共 83,545,623 字节，随后才评分。[清单](bound.json)的 SHA-256 为 `1b7aa8227acfa47399d609d65207dd0acb6090e08e3d2347104dd460accd9d1e`。
4. [adcfcdf](https://github.com/zhegu-sky/OccLoop/commit/adcfcdfea12712fdaee7b1ca2c9b2f3a31d3b317) 发布评分结果、独立复算程序、事后诊断及可重放案例。提交时间顺序与摘要可以核对本次实验流程。所有复算都在同一项目内，尚未经过独立研究团队验证。

## 从完整检出复算

在空目录按[部分检出说明](../reproduction.md)获取所需文件，把示例中的版本换成第 4 项。保留 LF 行尾，使用现有项目依赖和启用断言的 Python。本机使用 Python 3.12.14、NumPy 2.5.5，数值库单线程，未租用新算力。运行检出准备程序需要 Git 和仓库外一个尚不存在的目标目录。它先核验 49 个历史摘要，只在能还原原摘要时补回 11 个旧文件末尾的单个回车字符，保留源检出原样。

以下为 POSIX shell 示例。在仓库根目录开始。本机用 GitHub 再检出的文件完成相同的 16 项检查，另在开发目录通过 567 项 B45 回归测试。

```sh
python -B b4518_checkout.py ../occloop-joint
cd ../occloop-joint
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
lock=1b7aa8227acfa47399d609d65207dd0acb6090e08e3d2347104dd460accd9d1e
python -B -m unittest -q test_b4519d_joint
python -B b4519d_fit.py repeat
python -B b4519d_optics.py
python -B b4519d_quick.py --write
python -B b4519d_design.py verify --lock "$lock"
python -B b4519d_score.py --lock "$lock"
python -B b4519d_check.py --lock "$lock"
python -B b4519d_diagnose.py --lock "$lock"
python -B b4519d_ceiling.py --lock "$lock"
python -B b4519d_shift.py --lock "$lock"
python -B b4519d_examples.py --lock "$lock"
python -B b4519d_witness.py --lock "$lock"
python -B b4519d_live.py b45/timing/joint/depends.npz --method A6 --bit 0
python -B b4519d_live.py b45/timing/joint/depends.npz --method A6 --bit 1
python -B b4519d_live.py b45/timing/joint/rescued.npz --method A6 --bit 0
python -B b4519d_live.py b45/timing/joint/damaged.npz --method A6 --bit 0
```

- `b4519d_fit.py repeat` 对历史拟合进行字节核对。[另一套光学复算](../../../b4519d_optics.py)从复数图像矩重建轴角，换用增广最小二乘，拟合权重的最大绝对差为 9.13 × 10⁻¹⁴。
- [全量复核](../../../b4519d_check.py)默认检查清单、报表和此前生成的 16 份分片复核记录。若要重做成像积分和所有逐行复算，在它的命令末尾加 `--redo`。本机实际逐片重算了 192,000 张展开后的单台图像，核验所有物理路径、原读出、时钟、像素类和 [9 个新增读出](../../../b4519d_replay.py)的 11,796,480 个条件回答。用分解因子和三角方程重算似然，对数似然差最大绝对偏差为 7.67 × 10⁻¹²。见[完整计数](audit.json)。
- 复核程序初次运行在 M8 的早拍模板上遇到标量和向量拼接错误。修复拼接后，发现独立实现的双角换算多加了一次符号翻转。只修正评分后的复核实现，并对两个方向的分片和全量数据重查。事前冻结的仿真、读出、参数、评分、图像和答案均未更改。
- [诊断](../../../b4519d_diagnose.py)分解两两错误，[时刻下界](../../../b4519d_ceiling.py)合并所有同样的前六对图，[速度核查](../../../b4519d_shift.py)对比 D 的理想转角、干净第六对和实际输入。三者均不拟合模型。
- [逐帧核对](../../../b4519d_examples.py)抽取 192 条分层随机序列并加查 16 条冲突序列，对照六对前缀、九对状态、候选、两种回复下的决定和似然。可用 [depends.npz](depends.npz) 复核回复造成的翻转。[示例记录](stream.json)含真实标签和两种回复的结果，真实标签仅用于核对。
- [时刻反例](../../../b4519d_witness.py)为两种分叉各选一对相反真值，在两种选时下重放，共 8 份只包含实收图和名义信息的输入。核验[案例页](witness.html)嵌入的 56 张图与原始灰度数组逐像素一致。[记录](witness.json)给出分片和行号。
- 若要从零生成新样本的原始副本，另行检出第 2 项并准备新目录，再运行 `python -B b4519d_design.py make`。此命令在存在封存清单时拒绝重复生成。不同数值库、压缩库或平台可能在浮点末位或文件字节上有差异。

## 文件和单位

|文件|索引与含义|
|---|---|
|[design.npz](design.npz)|80 组的 seed、keep、flip、short。四块的放行组分别为 18，短中停各占 9 组|
|16 个以 raw.npz 结尾的分片|每片 40 组。F 或 D 表示分叉阶段，C 表示同窗偏转共模，T 表示成像退化。white 与 entry 存放前五对图，counts、index、pixels 存放稀疏尾图，link 提供反事实取图索引，planes 和 entrance 是光学测量。actual 等仿真变量只用于核对|
|32 个以 same.npz 或 cross.npz 结尾的分片|same 包含 OO、PP，cross 包含 OP、PO。每行按组、标定、快门执行、来源组合、左错检窗、右错检窗、世界枚举，共 40 × 2 × 2 × 2 × 4 × 4 × 2 行。joint 最后三维为排程、读出、回复，ratio 不含 M8|
|[groups.npz](groups.npz) 与 [summary.json](summary.json)|loss 的轴依次为 80 组、8 种条件、4 种故障来源、2 种同窗关系、6 个时钟、27 个读出。inside 是冲突层对全体错数的贡献。saved、lost 以 V 为参照。bounds 跨来源合并|
|[results.csv](results.csv)、[contrasts.csv](contrasts.csv)、[head_pairs.csv](head_pairs.csv)|列名后缀 20 表示单位为 1/20 次。转移表以 Joint 为候选，逐行和相同回复下的对照比较。gain_pp 为百分点，正数表示候选少错。冲突贡献的百分点分母仍为全部判断数|
|[mixture.csv](mixture.csv)|按单台取 O 概率重加权，权重和为 16，列名后缀 320 要除以 320 才得到 73,728 行等效规模的错数。主文按比例比较|
|[bounds.csv](bounds.csv)、[ceiling.csv](ceiling.csv)|前者逐时钟给出同图下界和配对见证行，后者含已选时钟、逐行理想值以及相同前缀统一选时的离线最小值。Pixel 表示允许理想读出。跨列不可相加|
|[safety.csv](safety.csv) 与 [baseline.csv](baseline.csv)|前者同时含全体和固定放行子集。后者核对原融合可用状态、G 与 B 的回退和各时钟实际选择|
|[diagnostic.csv](diagnostic.csv) 与 [transitions.csv](transitions.csv)|前者分解冲突和单对方向证据，后者只比较 I 与 A6 选时不一致的行。witness20 只计唯一分叉图恰好双目同时错检的下界|
|[ideal.csv](ideal.csv)、[shift.csv](shift.csv) 与 [changes.csv](changes.csv)|理想共同转动下旧风险公式的得分、每个 D 组的选时变化、按干净输入及实际故障分解的错误。无标签在线决策不使用这些字段|
