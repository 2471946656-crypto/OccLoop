# B45.18b-X 复算

[报告](README.md) · [预先登记](plan.md) · [同图构造和推导](proof.md)

## 版本

1. [先公布新干扰和检验](https://github.com/zhegu-sky/OccLoop/commit/5b5afdbb69ad3d5a624efb47b2608342c3e7dc42)。旧读出和权重不变。代码的输入与计算检查只用既有 fit 图像和独立构造的符号，不在新评估组上选规则。
2. [再封存新组图像、选时与两个上报分支的回答](https://github.com/zhegu-sky/OccLoop/commit/fa13eded4d1c1f4ecb5f127538798d616e3f4f3c)。本轮只有 X 一种替代机制，不能与前一面板拼接增加独立样本量。
3. [分组、得分及审计文件](https://github.com/zhegu-sky/OccLoop/commit/53b5200f1e10b7ef84291ee7f401b15a8461be7b)。复算使用此提交。

## 逐步复算

按照[上游说明](../reproduction.md)准备 Python 环境和 LF 换行的检出目录，获取 `53b5200f1e10b7ef84291ee7f401b15a8461be7b`。保留原先的输入目录。第一条命令先检查历史摘要，在独立目录中精确还原对应文件。下面使用 POSIX shell，所有命令依次执行。

```sh
python -B b4518_checkout.py ../occloop-exchange
cd ../occloop-exchange
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
lock=9850ed8a75a0950fe26ece34a9cf28989e55b64e11dac325434e33fadc36cf76
python -B -m unittest -q test_b4518d test_b4518d_stream test_b4518x test_b4518x_warning test_b4518x_signal
python -B b4518x_design.py verify
python -B b4518x_score.py --lock "$lock"
python -B b4518x_witness.py --lock "$lock"
python -B b4518x_warning.py --lock "$lock"
python -B b4518x_partition.py --lock "$lock"
python -B b4518x_order.py --lock "$lock"
python -B b4518x_audit.py --lock "$lock"
python -B b4518x_live.py b45/timing/exchange/example_A.npz --bit 0
python -B b4518x_live.py b45/timing/exchange/example_S.npz --bit 1
python -B b4518x_signal.py b45/timing/exchange/example_A.npz --bit 0
python -B b4518x_signal.py b45/timing/exchange/example_S.npz --bit 1
```

评分和样例程序逐项核对已有内容。审计程序默认重算统计并核验已完成分片的标识和合计。若要强制复算全部光学、物理及决策路径，给审计命令追加 `--redo`。若要另行生成全部图像，另外按版本 1 建立新副本并运行 `python -B b4518x_design.py make`。不要在已有封存数据上覆盖生成。不同数学库的浮点次序和压缩格式可能影响逐字节结果。

## 已做的复算

在本机 CPU 上完成全部 40 个分片的光学重建和计数复核，随后运行 B45 系列的 518 项回归测试，全部通过。另从 GitHub 按固定提交获取公开内容。评估数据封存提交变更的 82 个文件共 39,567,002 字节。逐个核对 Git 对象和完整文件。最后查询远端时遇到连接重置，恢复后核对了分支、全部文件及版本，确认一致才评分。结果版本另外核对 35 个文件。

在独立检出的公开版本中用 b4518_checkout.py 建立 1,828 个文件的工作副本，核验 49 个历史依赖，按原始摘要恢复其中 11 个文件末尾的回车。在限制向副本写入文件的条件下，上面的 12 条测试、验证和示例命令全部通过，包含 21 项专门测试、表格重算、同图反例、分歧提示、选时分解、分数排序和已完成的审计分片核对。两个示例及另取的 80 条流式序列都对照了封存的 J 边际。公开副本没有再次渲染或强制重跑全像素审计。各条命令复算的是同一批观测，不能视为外部数据的重复验证。

## 数据说明

- [新名单](design.npz)含 seed、keep、flip。新组与之前的 fit、dev、test、变速、停转、双路故障和已登记历史设计去重。共同停转 W 使用 D 或 DT 的 stop 入口图，不改变其他曝光。
- [清单](bound.json)锁定程序、权重来源、原始像素和条件回答。每个 F、D、FT、DT 有十个分片，各含 40 组。out 按 `(40,2,2,1,4,4,2)` 展平，轴依次为组、标定、执行、唯一替代机制 X、左故障窗、右故障窗、世界。左右故障窗 0 至 3 对应 0.375、0.75、1.25、1.625 秒。只在选中该时刻时将相应相机的来源切换到另一世界。上轮原始格式中其他替代源不用于本轮判定。
- choice 顺序为 014、034、U、Phase、C、V、Q。0 表示第七对拍 0.75 秒，1 为 1.25 秒。discrepancy 为第六对无向轴夹角的正弦平方。后续条件回答按两个实际排程、G/B/H/K/J/T/T2/E、上报 0 或 1 排列。完整光学和网络说明见[前一轮](../dual/reproduction.md)。
- [组级结果](groups.npz)按组、S/A、时钟以及必要时读出排列。[主表](results.csv)的 twins 计同故障时刻的同图世界对。classes 计实收图像等价类数，conflicts 计含两种真值的类数，ambiguous 计落在这些类里的判断数，lower 计少数标签之和。后三者分母含义不同。expected20 是按 95% 正确上报加权后总错误数的 20 倍。extra20 为超出当前观测下界的对应错误量。紧邻指标 n、late、dual 均按判断次数。[分层表](strata.csv)按分片和运动成像条件拆开。
- [检验表](contrasts.csv)记录 22 项组级比较。endpoint 为 lower 的比较只关心观测下界，error 比较实际身份错认率。gain_pp 为对照减目标的百分点差。[安全核查](safety.csv)枚举全部组的两张排程，每台相机单独筛查真实路径，同一输入不因被多个时钟采用而重复计入。
- [独立计算](../../../b4518x_audit.py)沿用前序独立光学校验，另外核对每个关键时刻单台相机的密集图像是否区分两个世界。再将各台观测编码成表观世界的二进制串，用直方图逐组重建像素等价类和少数类计数。全窗口下界只作离线计算。Q 的条件由复数轴夹角复核，实际数值与试验组中的阈值间隔可查[核验记录](audit.json)。这是项目内部交叉核验，未经过第三方复现。
- [同图示例索引](witness.json)列出在两个故障分配下逐字节相同的一份观测及其两个真值。文件 [example_A.npz](example_A.npz) 和 [example_S.npz](example_S.npz) 各自只包含一组图、名义标定、时间、极性和曝光宽度。独立接收程序只读当前已取得的画面，不能访问另一条轨迹或错误位置。
- [提示诊断](warnings.csv)只针对 Q，twice 为两次分歧，low_J 为 J 的原始偏好分数低于 0.95。mixed 为混合类，balanced 为平衡类，errors 为 J 经候选保护后的错误，raw_high_errors 为保护前的高分错误，后缀 _alert 表示对应项内触发提示的部分。[分组计数](warnings.npz)各字段用组、运动成像、S/A、提示规则四轴，顺序见[清单](warnings.json)。[提示函数](../../../b4518x_warning.py)的 after_observations 接收已运行到第八或第九对图的 Geometric 实例。
- [选时归因及合并分布](partition.csv)是方案登记后补充的解析检查，程序随结果版本发布。此处使用上面第 3 项结果版本的程序。missed_F_patterns 计没选 b 的 F 冲突排列，missed_D_cells 计没选 d 的 D 背景单元。known_mixed 与 hidden_mixed 分别按已知、未知两台是否同时出错时统计含两种真值的输入数。hidden_balanced 限于合并后票数相同的输入。后缀为 mixed 或 balanced 的 twice 列按合并分布计数。
- 看到两次分歧提示漏报后，增加[提示分数排序](ordering.csv)、[合并后的提示数](joint_alerts.csv)、[角度分布](angles.csv)和[错认代价](penalty.csv)作事后解释。程序随版本 3 发布，使用已封存输出。wins2 是正例比负例分数高的配对数乘二后加同分对数，pairs2 是所有正负配对数乘二。same_group 只在同一组内比较。两列之比为 AUC。[原始输出摘要](ordering.json)给出结果与程序校验值。
- [流式诊断](../../../b4518x_signal.py)在 Geometric 接收完九对图后从已接收的中心、方向、角速度和冻结参数计算两个提示，输出 J_preference 和 low_J。输出的 J 分数未校准，不会修改放行名单或发送设备动作。它只需要 [Q 接收程序](../../../b4518x_live.py)和[双目接收依赖](../dual/receiver.md#使用)。第 3 个版本才包含此附加读数及其[测试](../../../test_b4518x_signal.py)。
