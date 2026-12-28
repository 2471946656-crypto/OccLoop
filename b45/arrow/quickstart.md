# OccLoop B45.14 · 用一组双相机图片复核身份判断

[试验报告](https://github.com/2471946656-crypto/OccLoop/tree/main/b45/arrow) · [完整代码](https://github.com/2471946656-crypto/OccLoop)

解压 CPU 复核包后，在解压目录运行以下命令。仅需 Python 和 NumPy。本机检查使用 Python 3.12 和 NumPy 2.5。包内包含推断导入的项目代码、冻结参数、14 份模拟样例及独立的期望值文件，不需要下载训练图像或使用 GPU。

```sh
python b4514_quickcheck.py
python b4514_predict.py b45/arrow/examples/T_ramp_0.npz
python b4514_predict.py b45/arrow/examples/T_ramp_0.npz --benchmark
python b4514_predict.py b45/arrow/examples/Q_ramp_0.npz --benchmark
python b4514_predict.py b45/arrow/examples/L_ramp_0.npz --benchmark
```

## 怎么读结果

入口和出口各按测量平面的横坐标从小到大编号。`[1,0]` 表示出口第一件来自入口第二个位置。`[0,1]` 表示原序。推断只使用一个文件中的九对图像及相机信息。样例名和期望答案不会作为模型输入。

- `status` 为 `unique` 时，`conditional_exit_to_entry` 给出符合物理筛选的唯一身份。此结论依赖标定、测量误差、速度及坏帧上限成立。
- `ambiguous` 表示两个出口仍有可能，程序会保留两个候选。`incompatible` 为空集，`insufficient` 为输入不足。后三者的条件性映射均为空值。
- `--benchmark` 展示有候选时各方法的强制选择。`classical_direction` 使用传统方向测量与动态规划，`fitted_dp` 使用学习型方向估计与相同动态规划，`learned` 还会学习路径排序。三者都可能出错。`omitted_time` 只表示最优路径跳过的时刻。`direction_rad_s` 是受限的方向估计，居中曝光下为禁用时的零值。

## 四类事后样例

| 文件前缀 | 可复核的现象 |
|---|---|
| T | 两条镜像轨迹在居中曝光下完全同像。两种错时方案均能判对本组。 |
| Q | 换成短曝光、不同运动和成像条件后，编号 0 的输入中学习型排序器错认，共用学习型方向估计的动态规划选对。 |
| L | 极端反向输入中，学习型排序器选对，共用学习型方向估计的动态规划错认。 |
| R | 存在唯一的条件性身份。 |

`flat` 是同时居中曝光，`ramp` 是两相机按相反顺序逐步改变透过率，`offset` 是平均采光时刻与 ramp 匹配的两个偏移矩形曝光。数字后缀区分两次独立调用中的模拟世界。事后示例用于解释，不代表出现频率。

## 输入约定

输入是关闭对象反序列化的 NumPy 压缩包，恰有五个数组。`frames` 为 `uint8 [9,2,120,160]` 灰度图。`hom` 为 `[2,3,3]`，把运动平面映到各相机像素。`times` 为 `[-1,-0.75,-0.5,-0.25,0,0.75,1,1.25,2]` 秒。`width` 为九个窗口跨度，范围 0.020 至 0.044 秒。`polarity` 为九个 ±1，正值表示第一个相机偏晚，居中曝光时全为 0。

本工具限定于直径 0.140 的两个相同圆盘、速度不超过 0.16、可靠中心误差不超过 0.020、内侧三个时刻至多一次成对替换。运动尺度为仿真单位。任意实拍图像、错误相机时钟或未知光照均可能破坏假设。推断结果不能直接作为设备放行指令。
