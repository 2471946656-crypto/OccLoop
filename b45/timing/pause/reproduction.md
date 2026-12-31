# B45.18a 数据、程序与复算

[试验报告](README.md) · [预先登记](plan.md) · [因果树推导](limit.md)

## 版本与复现条件

- [883ccef 采样前公开方案、运动与生成程序](https://github.com/zhegu-sky/OccLoop/commit/883ccef6d0b50df7099a212138f7e4ebc6394c1e)。
- [08cef55 评分前封存图像、模型回答与检验代码](https://github.com/zhegu-sky/OccLoop/commit/08cef55ac20dbc0bf9c84d53a6d66ac46af48d0b)。
- [d9a88d7 结果、逐组统计和复核](https://github.com/zhegu-sky/OccLoop/commit/d9a88d74115712374d11f2e2c01c016856a54231)。

本机 CPU 复算，无模型重训。检出方法、上游目录和依赖版本与 [B45.18](../reproduction.md) 相同。将该页 git fetch 的最后一个参数换为 `d9a88d74115712374d11f2e2c01c016856a54231`，保留 LF 行尾，准备好 Python 环境。从检出的仓库根目录运行下列命令。前置程序在一个新目录还原 11 个历史文件末行的原始字节，只有与封存摘要相符才会写入。

```sh
python -B b4518_checkout.py ../occloop-pause
cd ../occloop-pause
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
lock=bdbf5c09602b908a8cc378b746f15e082cc2764eb8ed90f8f9e7491067d72988
python -B -m unittest -q test_b4518p
python -B b4518p_design.py verify
python -B b4518p_tree.py --lock "$lock"
python -B b4518p_score.py --lock "$lock"
python -B b4518p_check.py --lock "$lock" --tables-only
python -B b4518p_check.py --lock "$lock" --stop 1
```

最后一行先做第一个 40 组分片的图像、物理和决策核对。去掉 `--stop 1` 会复核全部。评分和复核命令对已有表只做一致性检查。诊断树遍历全部条件，但不读取任何模型的答案来选择拍摄时刻。

如需从零渲染，另外检出 883ccef，同样用 b4518_checkout.py 生成另一个新目录，保留 B45.18 的封存输入和所有旧设计。此时 pause 目录中只有 plan.md。运行 `python -B b4518p_design.py make`，用其新输出的摘要核对本轮公开摘要。新生成的数据应与已发表的表分开保存。

从 GitHub 回读 d9a88d7 后，在只含公开文件的新副本中核对了 49 个前置文件，按封存摘要还原了 11 个末行回车。以上六项运行均通过，涉及七项单元测试、封存核对、全部决策树、全量重新评分、40 项统计核对及首个分片的光学和物理复核。回读时不允许改写公开数据。全部十个分片的独立实现复核在原工作目录完成。

## 存储与计数

- [design.npz](design.npz) 固定 400 组的 seed、keep 和 flip。keep 在每个 20 组区间恰好 18 个为真。flip 是快门反序发生在第几次后续曝光，和故障发生的物理时刻分别处理。
- [bound.json](bound.json) 记录封存摘要。四类运动和成像条件 F、D、FT、DT 各十个分片。每片 40 组。N 是原运动，W 是入口共同停转。原始数据沿用[同一无损相机格式](../method.md)。D、DT 的 raw 文件多存一个 stop 项，重放 W 时只用它替换 entry。其余字节相同。F、FT 的 N 与 W 完全一致，只各存一次。
- 每个 N、W 答案分片在 [b4518p_design.py](../../../b4518p_design.py) 的 scene 函数中与相机包配对。前五轴为组、标定、执行、八个错检事件、两世界。choice 依次为 014、034、C、Phase、Memory、Rule，extra 为 U、V。policies 再区分两张实际拍摄表、G/B/P/K/H/T 和快门报告值。世界序号无法直接作为出口真值。入口检测顺序可能随曝光而改变，评分前用两端几何重新对齐。
- [groups.npz](groups.npz) 的 loss 按 R/M、N/W、组、选时、读出排列，以二十分之一次错认为单位。读取时用同一 keep。correct 和 flipped 表示快门上报正确与错误时各自的错认次数。twins 以相反身份的世界对为单位。[results.csv](results.csv) 给出直接百分比。
- [strata.csv](strata.csv) 按分支、成像与分片记录关键机会。20 后缀表示二十分之一次错认。[pairs.csv](pairs.csv) 将 F 与相同条件的 D 匹配，DT 对应 FT。both_right 表示两次选时均对，both_wrong 表示两次都错，early_early 与 late_late 表示两者均选早或均选晚。
- [trees.csv](trees.csv) 在每个组记录两种成像、两种标定和两种执行共八个单元。每单元八对世界。optimal 是最小同图对数之和，fixed 是最佳固定计划的同图数之和。same_prefix 是相应关键 F 与 D 的六对输入都相同的单元数。另见[汇总](trees.json)。
- [swaps.csv](swaps.csv) 是封存回答的解释性分解。NN、NW、WN、WW 中第一位是实际给身份读出 H 的成像条件，第二位是供选时器决定早晚的条件。只有 NN 与 WW 是原始可执行方法。交叉两列只用于描述更换部件的两条路径。changes 统计拍摄时刻变化，rescued、lost 分别统计由错到对、由对到错。不用交叉列新增主张或调参。
- [contrasts.csv](contrasts.csv) 的 gain_pp 是参考减待验的百分点，区间为配对的整组重采样。最后四行是 N 减 W，其余行在同一条件下比较。判据和顺序见[事前方案](plan.md)。[guard.csv](guard.csv) 按全部和放行分别列候选保留。[summary.json](summary.json) 的 unique 按实际保存的不同记录计，by_condition 对 N、W 各计一次完整预算。重复条件不作为新的独立组。

## 检查边界

[第二份复算](../../../b4518p_check.py)用另一套几何与投影验证 N 的每张原图。对 W 独立求出入口九个曝光点，核对共同停转的 D 与已重建的 F 平面位置和图像相同，且其余曝光均落在受影响的时间区间之外。再从相机图像复算两种触发时间、物理路径、条件回答和组内差值。检查程序使用前序阶段的参考实现，仍属同一项目的内部交叉核对。不同环境可能有浮点末位差异，不能将本机零差异视为跨平台保证。
