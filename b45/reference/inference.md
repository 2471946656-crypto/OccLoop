# 四帧白光历史与一次自主补拍

[独立程序](recover.py) · [九对图示例](example.npz) · [仿真条件](plan.md) · [结果与局限](README.md) · [逐帧程序与测速](online.md)

将 `recover.py` 和 `example.npz` 下载到同一个目录，用已安装 NumPy 的 Python 在该目录运行。无需读取模型仓库、训练集或工件标签。

```sh
python -I recover.py example.npz
python -I recover.py example.npz --reported-flip 0
```

示例固定选原始顺序中第一个放行组，在常规成像、D 运动、T 稳定色差、J 相机突偏、L 彩色入口照明下取第一个世界。它仅含被实际选中的图像和可见元数据，没有种子、放行位、光学误差、身份或其他补拍时刻的图像。程序选 B，补拍时刻为 1.625 秒。查询下标 7 对应的第 8 对图（1.625 秒）的状态，若回复为 0 则强制作答 0。**此例仍有两个物理可行的身份。** 程序没有对接设备，也不会授权工件放行。

## 输入顺序

四对历史图在 −1、−0.75、−0.5 和 −0.25 秒以白光拍摄。第 5 对为 0 秒的彩色调制曝光。这五对图在各自的 160 × 120 像素阵列上保留原始 Bayer 读数，第一台相机使用 RGGB，第二台使用 GRBG。程序逐帧估计通道增益。四帧校正的记忆量为每镜头、每个轮廓假设五个实数，共 80 个实数。运行中还需要几何、图像和临时求解数组。

```python
import numpy as np
from recover import schedule, query

with np.load("example.npz", allow_pickle=False) as archive:
    packet = dict(archive)
prefix = {key: (x if key == "hom" else x[:5]) for key, x in packet.items()}
choice = schedule(**prefix)
print(choice["clock"], choice["supplement_seconds"])
request = query(**packet)
print(request.index, request.seconds, request.candidates)
print(request.resolve(0))
```

- `gray` 为 `uint8`，形状为 (5 或 9, 2, 120, 160)，按时间、相机、行、列排列。后四对图为仿真器的灰度积分图。模型假设亮圆盘、暗背景，两件半径均为 0.070。没有做通用目标检测。
- `hom` 为两台相机各自的 3 × 3 标称工作平面到像素映射。其余三个一维数组与图像按时间对应。`times` 为时间戳，`width` 为 20 至 22 毫秒的曝光时长，两者单位均为秒。`polarity` 为 ±1 指令。输入方负责保证[曝光编码](pilot-plan.md)和格点次序。
- `schedule` 只接收五对图。分数非负时选 B，其余选 A。分数没有概率含义。A 的后四次拍摄为 0.375、0.75、1.25、2 秒，B 为 0.75、1.25、1.625、2 秒。`query` 检查已有九对图与选择的时间表是否一致。
- `resolve` 只接收一个上报位。本轮主评中准确回复均为 0，参见[执行与上报的区别](status.md)。0 表示上报曝光极性与指令相同，1 表示相反。按工作平面横坐标排序，`forced_exit` 为 0 表示入口横坐标较小的工件对应出口较小者，1 表示对应出口较大者。`candidates` 同时有两项时，必须区分强制决定与唯一解。
- 默认策略为 `memory_logit48`。命令行 `--policy` 或函数参数 `policy` 还可以选择 `current_logit48`、`plug_logit48`、`memory_fisher48` 和 `paired_logit48`。各自决定补拍时刻。若选到不同的时刻，不能把同一条九对图输入当作另一条策略实际看到的画面。

## 验证

[导出器](../../b4517_export.py)把原项目的推断函数与冻结参数合并到一个文件。[逐包核对](../../b4517_portable.py)与[独立图像和路径核对](../../b4517_verify.py)承担不同职责。前者检查独立文件与原批量预测是否一致，后者另写投影、轮廓求解与物理筛选程序。两项都沿用 V003 仿真假设。

[云端逐包核对](replay.json)覆盖 L 下四种运动与成像组合、四种色差、两种相机状态和 960 个工件组，包括未放行的输入。主方案共 30,720 个五对图前缀、61,440 个九对图输入。选时一致，分数绝对偏差不超过 10⁻⁹。查询地址、可行路径、候选集合以及两个可能回复下的 122,880 个回答均一致。另用五种策略各自选中的图像做了合计 480 次单条接口调用。这些是程序验证次数，正式身份评估仍只计预定的放行组。

该作业把统计复核、图像回放和单文件核对分成了不同步骤。[原始作业](https://github.com/zhegu-sky/OccLoop/actions/runs/52923801639)中统计复核受抽样版本影响而失败。上述两项图像相关步骤成功。详见[复算记录](reproduction.md)。


需要逐对图输入时使用 [`online.py`](online.py)。它仅保留主选时和强化动态规划。两套程序均覆盖主方案全部 61,440 份输入，逐帧检查中额外对其中 60,416 份测试了缓冲区复用。见[计时与覆盖结果](online.md)。
