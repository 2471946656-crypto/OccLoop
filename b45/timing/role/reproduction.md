# B45.19b 复算与数据索引

[报告](README.md) · [预登记](plan.md) · [方法](method.md) · [失效分析](diagnosis.md)

## 版本与封存顺序

1. [ac56204](https://github.com/zhegu-sky/OccLoop/commit/ac56204c0232bfb8689691ed861705ec0b646a7f) 在训练前登记采样、两类配对、统计单位与 38 项比较。
2. [27c409c](https://github.com/zhegu-sky/OccLoop/commit/27c409cd592ab03d8cad2adce7f9f4bfcd2f93e7) 只用历史 fit 图像完成训练，锁定参数、三类新轨迹、强对照、读出和评分。权重文件 SHA-256 为 `d9387553c74bc4c929bc38404a89edc1730283482d07a84e8b06dc187dc028d9`。
3. [7cd30b5](https://github.com/zhegu-sky/OccLoop/commit/7cd30b529b115132af4ee8b9aa75c7c9eaf7c33e) 保存 18 个相机分片、18 个回答分片、名单和摘要清单。远端独立检出 38 个文件、40,524,992 字节并逐字节确认后评分。封存文件 [bound.json](bound.json) 的 SHA-256 为 `d4bdcd9c1ff198932034db4e9104aa30eb6a964598d56330a5fdc955a13f22df`。
4. [6f45df5](https://github.com/zhegu-sky/OccLoop/commit/6f45df50c85776af5254992bf075220369d47ac3) 保存试验结果、独立复算、逐帧输入示例及描述性分析。

## 最小复算

只需 Python、NumPy 及以下三个文件。将[轻量复算脚本](../../../b4519b_quick.py)、[各组统计](groups.npz)和[38 项比较](contrasts.csv)放在同一目录并进入该目录。运行

```sh
python -B b4519b_quick.py .
```

脚本核对两个结果文件的摘要，独立重建试验组号与放行名单，从组内计数得到所有净差、胜负、精确检验和自助区间。可加 `--write` 在文件缺失时生成[216 行逐组主结果](primary.csv)。若在完整仓库根目录执行，不加末尾的点。此路径不验证原始画面和决策生成过程。

## 从公开版本重放

按[上游部分检出说明](../reproduction.md)取代码和数据，将示例中的提交替换为上面的第 4 项。保留 LF 行尾，并使用原项目的依赖。本机使用 Python 3.12.14、NumPy 2.5.5 和单线程 CPU。以下是 POSIX shell 示例。检出脚本在仓库外创建一个新目录，核对 49 个历史摘要。它只在能精确还原历史文件摘要时补上最后一行缺失的回车，不改检出目录或本轮数据。

```sh
python -B b4518_checkout.py ../occloop-role
cd ../occloop-role
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
lock=d4bdcd9c1ff198932034db4e9104aa30eb6a964598d56330a5fdc955a13f22df
python -B -m unittest -q test_b4519b_role
python -B b4519b_quick.py
python -B b4519b_design.py verify --lock "$lock"
python -B b4519b_score.py --lock "$lock"
python -B b4519b_check.py --lock "$lock"
python -B b4519b_mechanism.py --lock "$lock"
python -B b4519b_conflict.py --lock "$lock"
python -B b4519b_examples.py --lock "$lock"
python -B b4519b_live.py b45/timing/role/L.npz --bit 0
python -B b4519b_live.py b45/timing/role/R.npz --bit 1
python -B b4519b_live.py b45/timing/role/miss.npz --bit 0
python -B b4519b_fit.py repeat
```

- [训练复算](../../../b4519b_fit.py)仅在最后一步重算权重并对比已有字节。不同数值库可能造成末位差异。禁止关闭 Python 断言。
- [评分](../../../b4519b_score.py)读取封存结果，校验回答与保护，再重算各组计数和 38 项检验。已有表格均要求内容一致。
- [独立审计](../../../b4519b_check.py)默认重算主表、配对、符号检验与组自助，核对预先保存的光学审计分片、输入和程序摘要。给该命令追加 `--redo` 可逐组重建曝光积分、每路像素、身份路径、选时和读出。程序独立重写本轮轨迹与读出，沿用前几轮的复核工具。属于项目内部检查。
- 若从生成前重建，在另一个目录检出第 2 项，完成相同的准备，再运行 `python -B b4519b_design.py make`。已封存目录拒绝覆盖。重新压缩时的字节差异会影响摘要。
- [逐帧程序](../../../b4519b_live.py)只接收六对前缀或九对按选时器要求拍摄的实际输入。用 hom 初始化，随后每次输入左右两张 120 × 160 灰度图、曝光宽度、极性和时间。第六对后输出选时，第九对后输出候选集合、强制排序和未校准分数。示例命令中的 bit 表示快门上报值，计入一次模拟查询的观测预算。J、V 和 Rnet 均忽略此位。F0 与 F1 是固定 034 的反事实对照，部分记录与 I 实际选择不同，不应强行送给只接受 I 排程的接收器。

## 单独核对选时

在同一根目录运行以下 Python 片段。观察时刻的决定与上述身份评分分开，包含未放行的组。Z 根据两个转角是否都非负决定晚拍，I 是冻结权重产生的动作。新批次有 184,320 个决定，I 选晚 142,080 次，和 Z 的动作差为零。

```python
from pathlib import Path
import numpy as np

folder = Path("b45/timing/role")
rows = late = changes = 0
for file in sorted(folder.glob("*_out.npz")):
    with np.load(file, allow_pickle=False) as out:
        actions = out["choice"]
        rule = (out["turn"] >= 0).all(1)
        np.testing.assert_array_equal(rule, actions[:, 7])
        rows += len(actions)
        late += int(actions[:, -1].sum())
        changes += int((rule != actions[:, -1]).sum())
assert (rows, late, changes) == (184320, 142080, 0)
```

## 数组和计数

- [design.npz](design.npz) 存放 seed、keep、flip。每个相机与回答文件均有 40 个组。运动名依次 F、L、R、FT、LT、RT，末尾 T 表示成像退化。相机文件的格式见[历史字段说明](../risk/reproduction.md)。原图按非零像素稀疏保存。真实路径 actual 只在训练及评估端使用。
- 每份回答沿用组、标定、快门执行、X/Y、左故障窗、右故障窗、真值世界的展平顺序，形状 (40, 2, 2, 2, 4, 4, 2)。每台四个潜在窗口依次为 a、b、d、e。lookup 的首轴是早拍或晚拍，其余回答的第二轴才是早拍或晚拍。choice 最后一列为实际时钟 I。policies 存 G、B、H、K、J、T、T2、E 在两种快门回复下的输出。extra 依次为 E6、M6、V、Vote、Plain、Flat、Drop、Rnet，均与回复位无关。values 给出这八项中末六项的保护前得分，stages 为学习与固定两个阶段判断。
- [groups.npz](groups.npz) 的 loss 依次按组、运动成像、X/Y、S/A、014/034/I、16 个读出排列。pair 依次为组、普通或退化、LR/F、X/Y、S/A、读出、四种配对结果。配对结果为都正确、正确变错误、错误变正确、都错误。F 的真值相反，LR 的真值相同。每张表中编号以 20 结尾的数值须除以 20，保留 5% 误码的精确期望。置信计数、判断次数和组数用原单位。[summary.json](summary.json)列出完整顺序。
- [contrasts.csv](contrasts.csv) 的净差和区间以名称结尾区分二十倍计数和百分点。正值有利于 Rnet。比较在组内汇总后才做 20,000 次有放回的组自助。描述区间取从 1 数起第 500 与第 19,500 项。组检验使用排除平局后的双侧精确符号检验，阈值 0.05/38，且整体差值、组胜负、区间的方向必须一致。
- [routing.npz](routing.npz)和[conflicts.npz](conflicts.npz)是评分后的描述性复核，列顺序见[routing.json](routing.json)和[conflicts.json](conflicts.json)。不改变训练参数或主表。所有汇总中的 All 与其分层、不同排程、X 与 Y 共用组，不能加总扩大独立样本量。

## 已验证的范围

在发布结果的第 4 项提交上，从 GitHub 单独检出并准备了含 2,031 个文件的工作目录，修复 11 个已知旧文件的末行回车。上述 12 条复算命令全部通过。其中包括 10 项专项测试、从公开分组数据独立验证 38 项比较、复算 720 条逐帧输入、核对 7,200 个回复条件下的读出结果，以及在历史 fit 组重新训练后确认权重文件逐字节相同。本机全部 546 项 B45 回归测试通过。

首轮[独立核验](audit.json)重建了 216,000 张展开图，核对 368,640 份排程输入、5,898,240 个原读出条件回答和 2,949,120 个补充读出回答。公开副本执行默认审计路径，校验已完成的光学复核记录与计数，未再渲染一次。数据来自同一仿真器，以上没有外部设备或第三方参与。

[逐帧核对记录](stream.json)覆盖 178 条早拍和 542 条晚拍。接收器计入的历史数组占 1,224 字节，不含模型参数、标定、图像缓冲、临时变量和解释器开销。展示页的 108 张嵌入图均无损还原并逐像素比较。已检查 1,160、390、320 像素宽的版式。
