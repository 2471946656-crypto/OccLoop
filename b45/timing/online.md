# B45.18 · 只给已到达的图像，何时触发下一次观测？

[逐帧程序](stream.py) · [选时与身份参数](network.json) · [光学与物理模块](../reference/online.py) · [早拍样例](example_014.npz) · [晚拍样例](example_034.npz)

这个小程序在每次收到一对图后更新记忆。它不知道分叉发生在哪一段，也没有身份标签、故障位置、未来备选图或放行名单。第六对图到达后才决定第七对图的时刻。第九对图到达后返回物理候选、一次查询地址和有条件的强制回答。没有相机控制、生产放行或设备驱动功能。

## 最小示例

运行以下示例需要 Python 3.10 或更高版本、NumPy、以上三个程序或参数文件以及对应的样例。把它们按仓库目录保留，或将 stream.py、network.json、online.py 放入同一个目录。样例来自开发组，各含九对实际被选中的模拟图像。样例没有备用分支图像，也没有真实身份列。

```sh
python -B b45/timing/stream.py b45/timing/example_014.npz --bit 0
python -B b45/timing/stream.py b45/timing/example_034.npz --bit 1
```

这里的 bit 只是演示查询如何返回。0 表示报告按指令执行，1 表示报告反序。新读出 H 在两种上报下回答相同，强化动态规划 G 可以改变回答。解码 B 和其他完整对照见[批量参考实现](../../b4518_live.py)。

进入 `b45/timing` 目录后也可按到达顺序交给模型。

```python
import numpy as np
from stream import Stream

with np.load("example_014.npz", allow_pickle=False) as packet:
    model = Stream(packet["hom"])
    for frame, dt, sign, time in zip(packet["gray"], packet["width"],
                                     packet["polarity"], packet["times"], strict=True):
        assert time == model.expected_seconds
        event = model.push(frame, dt, sign, time)
        if isinstance(event, dict):
            print(event["clock"], event["remaining_seconds"])
        elif event is not None:
            print(event.seconds, event.candidates)
            print(event.resolve(0))
```

第六对图固定在 0.375 秒。014 会请求 0.75、1.625、2 秒三次拍摄，034 请求 1.25、1.625、2 秒。时刻不符、图像格式不符或曝光指令超出规定范围时会被拒绝。每条序列需要单独的 Stream。最终的 0 与 1 分别表示按入口与出口的检测中心排列，身份对应保持或交换。ambiguous 为真时，物理规则允许两种身份。即使 H 已输出一个值，也不表示可以直接驱动机械臂。

## 本机计时和逐帧等价性

使用 240 个开发组，每组按[固定脚本](../../b4518_runtime.py)取一条序列，四次预热后计时。共 141 次选早、99 次选晚。所有选时、实拍时间、保留候选、请求位置、H 与 G 的 960 个条件回答均与批量记录一致。这里的 960 为 240 个组乘以 2 种读出和 2 个上报值。

| 已收到对应双目图之后 | 中位耗时 | 第 95 百分位 | 最大值 |
|---|---:|---:|---:|
| 入口光学记忆 | 17.351 ms | 22.221 ms | 53.051 ms |
| 第六对图后的选时 | 1.032 ms | 1.590 ms | 14.285 ms |
| 出口的候选与回答 | 5.873 ms | 8.802 ms | 36.001 ms |
| 一段九对图的推断总和 | 93.836 ms | 108.248 ms | 329.319 ms |

计时环境为本机 Windows、Intel Core i9-14900HX、Python 3.12.14、NumPy 2.5.5，OpenBLAS、OMP 限单线程。程序没有调用 GPU。每次 push 的计时从图像已在内存中开始，不含仿真、曝光、传输、设备通信、机械响应或等待下一张图。总和不代表序列的墙钟持续时间。最短选时余量按 0.75 秒触发计算，从第六次曝光结束到下一次开始为 354 毫秒。没有一次选时计算超过该值。这组数据不足以证明端侧设备的实时性。

[逐帧原始耗时](runtime.csv) · [汇总和文件摘要](runtime.json)

数值历史缓冲区共 1,032 字节，包括光学历史、九对中心、两种角速率和入口摘要。没有长期保存图像。相机矩阵、网络权重、解释器、系统库和临时工作区不在这个数字内。C 使用 10 个输入加截距，H 有 1,281 个参数。两个数字都不代表整个视觉系统的参数和存储开销。
