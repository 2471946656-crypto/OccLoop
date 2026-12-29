# 在单个仿真序列上运行 OccLoop

[单文件推断](recover.py) · [单条输入](example.npz) · [运行核查](portable.json) · [全组验证方案](plan.md)

这个最小程序包含交错曝光的选时和 `one_guard_dp` 身份判断，只依赖 NumPy 和 Python 标准库。没有训练器、仿真器、真实标签、另一条轨迹或可供查表的其他组。它不控制相机，也不会给生产线发送放行信号。

## 快速试用

将 [recover.py](recover.py) 与 [example.npz](example.npz) 保存到同一目录，运行

```sh
python -I recover.py example.npz
python -I recover.py example.npz --reported-flip 0
```

第一条列出补拍时间、状态查询地址和物理候选集合。第二条假设查询答复为“按指令执行”，给出强制身份选择。`--reported-flip 1` 表示此次查询收到极性反转的答复。仿真中所有曝光都按指令执行，主分析使用 0，另对 5% 独立反报做解析积分。没有让模型查询正确身份。

输入样例取自首个放行组的 D、J、M 条件，第一条世界轨迹。相机在入口刚出现相对偏转。文件中只有所选九对图。没有记录工件组编号、真实运动或放行决定。给出的样例用来核查接口，不代表整体准确率。

## 接入一条已有仿真流

```python
import numpy as np
from recover import schedule, query

with np.load("example.npz", allow_pickle=False) as f:
    packet = dict(f)

prefix = {k: (a if k == "hom" else a[:5]) for k, a in packet.items()}
decision = schedule(**prefix)
print(decision["supplement_seconds"])

request = query(**packet)
print(request.index, request.seconds, request.candidates)
print(request.resolve(0))
```

第一步只传入入口及之前的五对图。`schedule` 返回的 `margin` 大于等于零选 B，否则选 A，分数未经概率校准。在独立仿真中，应按这三个时刻和两秒出口采集余下四对图。`query` 会从前五对重新计算时间表，拒绝与已选时刻不一致的输入。由一个上报的状态位决定该次强制选择。组之间不共享上下文。

| 输入 | 含义 |
|---|---|
| `gray` | 形状为 (5 或 9, 2, 120, 160) 的 `uint8` 灰度图。背景为零，两个已知半径的明亮无标记圆盘。只有入口采用棋盘时间权重。 |
| `hom` | (2,3,3) 标称工作平面到像素的单应矩阵。坐标顺序为横向、纵向。 |
| `width` | 每对图的实际积分宽度，以秒计，0.020 至 0.022。 |
| `polarity` | 每个触发时刻的正负时间码指令。 |
| `times` | 前五项固定为 −1、−0.75、−0.5、−0.25、0 秒。A 继续取 0.375、0.75、1.25、2 秒。B 取 0.75、1.25、1.625、2 秒。 |

`index` 是九对图中的零起始下标，`seconds` 是对应时刻。入口工件与出口工件按估计工作平面的横坐标从小到大排序。`forced_exit` 为 0 时，入口较小者对应出口较小者，为 1 时对应较大者。`candidates` 同时含 0、1 时，物理证据仍然允许两种分配。此时 `ambiguous` 为真，不能把强制选择解释为可靠的单解。

## 控制与局限

`policy` 也可指定 `fisher48`、`fisher16` 或 `weighted`，分别为同曝光两种局部 Fisher 和精度加权。不同选时策略可能需要不同的后四对图。现成的九对图不一定适合其它策略。程序会拒绝空白图、无效投影、非唯一历史关联或无候选路径。它无法仅凭图像验证物理装置的实际快门顺序、拍摄时刻和工作平面标定均正确。

[导出器](../../b4515l_export.py)从已提交源代码中提取测量、边缘和几何函数，固定参数和约束，并重建单条输入。[单条调用与批量核查](../../b4515l_portable.py)对 M 的全部 14,080 条前缀选时、28,160 份所选时间表的身份输入和 56,320 个两种状态答复下的强制判断，与正式评分前冻结的预测逐一比对。还检查查询地址、24 个物理候选路径和身份集合。额外用 192 次单序列调用覆盖四个接口策略。

本机 CPU 的单条样例在预热 5 次后重复 120 次。单独调用选时的中位耗时为 11.59 毫秒，95 分位为 15.61 毫秒。九对图查询和返回结果的中位耗时为 20.08 毫秒，95 分位为 29.59 毫秒，包含程序对选时的再次核对。两段均不含图像采集、硬件等待、磁盘加载与进程启动。结果只反映一条仿真样本和本机条件，不代表部署帧率。

复核导出文件可从完整仓库根目录运行

```sh
python -I b4515l_export.py
python -I test_b4515l_portable.py
python -I b4515l_portable.py
```
