# B45.17 · 逐帧选时与身份恢复

[逐帧程序](online.py) · [示例数据](example.npz) · [测量前的计划](online-plan.md) · [原始计时](runtime.csv) · [汇总及校验值](runtime.json) · [原始云端作业](https://github.com/zhegu-sky/OccLoop/actions/runs/52926264374)

**在同一台云端 CPU 上，收到入口图到返回补拍计划的中位耗时从 41.36 毫秒降至 9.09 毫秒。** 原接口收齐前五对图后一次性计算。新接口在每对图到达时就更新历史，入口时只计算新证据。每个样本的全部处理时间也下降了，因为查询阶段可以复用已算过的图像统计量和路径输入。

## 如何试用

下载上方程序和示例到同一目录，使用装有 NumPy 的 Python 3.12。可离线运行，不需要仓库的其他文件、相机、标签或服务。

```sh
python -I online.py example.npz
python -I online.py example.npz --reported-flip 0
```

示例在 0 秒选择 B，计划在 0.75、1.25、1.625 秒拍摄，出口为 2 秒。查询编号 7（从 0 开始）对应 1.625 秒。上报位为 0 时返回 `forced_exit=0`。两个身份仍同时可行，输出中的 `ambiguous=true` 应保留。强制判断不足以单独决定工件放行。

```python
import numpy as np
from online import Stream

with np.load("example.npz", allow_pickle=False) as sample:
    stream = Stream(sample["hom"])
    # 模拟按时间到达。每次 push 只传入当前一对图。
    frames = zip(sample["gray"], sample["width"], sample["polarity"],
                 sample["times"], strict=True)
    for i, (pair, width, sign, seconds) in enumerate(frames):
        assert seconds == stream.expected_seconds
        event = stream.push(pair, width, sign, seconds)
        if i == 4:
            print(event["clock"], event["supplement_seconds"])
        elif i == 8:
            print(event.index, event.seconds, event.candidates)
            print(event.resolve(0))  # 示例假设设备上报与指令一致
        else:
            assert event is None
    assert stream.expected_seconds is None and stream.state_bytes == 960
```

使用新序列时重新建立 `Stream`。入口前四次与入口后前三次更新都返回空值。第 5 对图触发选时，第 9 对触发对一次历史曝光极性的查询。实际推断只允许一个回复。各次图像格式和状态位定义见[输入说明](inference.md)。时间值为模拟时刻，错误的时刻表会被拒绝。当前实现只支持锁定的 L 调制入口、`memory_logit48` 与 `one_guard_dp`。

流中保留 80 个历史统计量、36 个坐标值和 4 个运动读数，共 120 个双精度数，占 **960 字节**。另有两台相机的标称投影矩阵 144 字节。流对象不持有过去的原图。上述计数排除了计数器、模型、当前输入、临时计算、对象与解释器。不能据此推算实际峰值内存。

## 同一输入的配对测量

采用[已冻结的输入与决策](bound.json)，在 16 个放行组上遍历 4 种运动与成像组合、4 种光学条件、2 种相机状态和 2 个世界。每次 9 对图。取样与阈值在云端计时前[公开](https://github.com/zhegu-sky/OccLoop/commit/05f290bfc17a046c2b9ab43afbb6c02e9ced4d09)。这是工程复用，共有 16 个工件组，不能将 1,024 份输入当作新增的独立评估组。

在 Ubuntu 24.04、Python 3.12.3、NumPy 2.5.5 的同一标准托管 CPU 实例上，限制数值库为单线程。先用公开示例交替预热 5 次，正式计时中两种程序各先执行 512 次。两者均使用同一份只读数组。计时边界见[测量脚本](../../b4517_bench.py)。不计文件、解压、采集、触发、通信或等待回复。计入一次 `resolve(0)`，另一次可能回复只做一致性检查。单位为毫秒。

| 接口与阶段 | 中位 | 95 分位 | 最大值 |
|---|---:|---:|---:|
| 批量，入口后选时 | 41.359 | 42.904 | 46.835 |
| 逐帧，入口后选时 | 9.088 | 9.421 | 11.581 |
| 批量，后续查询含复查选时 | 51.277 | 52.996 | 56.276 |
| 逐帧，初始化与前四次更新 | 34.477 | 35.663 | 38.626 |
| 逐帧，后四次更新与查询 | 4.839 | 5.134 | 8.533 |
| **批量，全部处理** | **92.684** | **95.571** | **100.034** |
| **逐帧，全部处理** | **48.400** | **50.125** | **54.276** |

总时间先在同一输入内相加，再跨输入求分位数。按两端中位数之比，入口耗时下降 78.03%，全部处理下降 47.78%。若先做逐对相减，入口和全部处理分别节省 32.244 和 44.275 毫秒（中位）。按先后顺序拆开，两组入口节省中位数分别为 32.332 和 32.178 毫秒。1,024 份输入的两项耗时均下降。未删样本，未重复试跑择优。

1,024 次选时、查询地址、候选集以及两种可能上报下共 2,048 个回答全部相同，选时分数最大绝对差为 0。通过了预定的中位数和 95 分位判据。当前结论限于这一台机器、这批模拟输入和这对实现。部分计算提前到了历史图到达时，批量版查询另有重复计算。结果不能用来证明模型更准确、真实设备能按期触发或所有批量实现都较慢。

## 核查

在仓库根目录运行 `python b4517_bench.py verify`。程序从已锁定的放行位、观测时刻、查询与回答重建每行元数据，核对 CSV 并重算全部分位数。[云端输出与本机重算](runtime.json)的数值和指纹相同。原始计时列的单位为微秒，由纳秒钟读数就近取整。若需在另一台机器上测速，使用 `python b4517_bench.py measure`，新读数只打印到终端，不覆盖历史测量。
