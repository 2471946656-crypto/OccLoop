# B45.14 · 从单个样例到全部测试的复算

[结果与解释](README.md) · [采集假设](method.md) · [原始图像](bank) · [指标定义](../../b4514_score.py) · [逐个输入的推断](../../b4514_predict.py)

## 1. 不训练即可复核

**检查单次推断。** 下载 [CPU 复核包](https://github.com/2471946656-crypto/OccLoop/raw/main/b45/arrow/OccLoop-B45.14-CPU.zip)并解压。可先对照 [SHA-256](portable.sha256)。在解压目录，使用有 NumPy 的 Python 运行下面三行。[使用说明](quickstart.md)列出输入形状和返回值。该小包只提供 14 个说明性输入、冻结模型、项目依赖代码与参考输出。

```sh
python b4514_quickcheck.py
python b4514_predict.py b45/arrow/examples/Q_ramp_0.npz
python b4514_predict.py b45/arrow/examples/Q_ramp_0.npz --benchmark
```

第一个命令检查 14 份输入。第二个显示两个候选仍然存活。第三个额外显示三种强制选择，可与[独立存放的期望值](examples/expected.json)比较。选取 T 第 0 组、Q 第 49 组、L 第 14 组、R 第 1 组作为事后例子，编号从 0 起。它们不参与新一轮选参。

**检查全部登记数据。** 在完整仓库根目录执行以下命令。这条命令只读文件，无须训练、重新生成图像或导入仿真库。

```sh
python b4514_review.py
```

[只读复算程序](../../b4514_review.py)只依赖标准库和 NumPy。它先核对固定清单和 118 个文件摘要，再从逐项输出检查 8,160 个互异组号、每个区块的 18 / 20 名单、两个镜像世界的相反出口和各方法的配对错误。从 24 条路径的排除位重算出口集合。预期末尾四项计数为 19,008、8,166、10,842、24,990，依次是候选检查总数、唯一且正确、两解、保留的真值相容路径。此命令复核存档答案和原始数据摘要，不运行图像测量。

## 2. 发布顺序

| 提交 | 本次已固定的内容 |
|---|---|
| [ff54eeb](https://github.com/2471946656-crypto/OccLoop/tree/ff54eeba9e0e2d43f2dd32fb3d654bf73b1e3c79/b45/arrow) | 生成试验数据前，登记问题、采集预算、主要终点、五项比较、误排与解释边界 |
| [8b0137d](https://github.com/2471946656-crypto/OccLoop/tree/8b0137d937992b964a1883a2f0ff9ab5bf97bfce) | 生成开发图像前，固定相机、分组、噪声、候选、模型训练和主要检验代码 |
| [ec5768d](https://github.com/2471946656-crypto/OccLoop/tree/ec5768dde3877d176823651a4efc1639fbd63669/b45/arrow) | 生成测试图像前，固定 30 个开发分片、参数、并列顺序与投票 |
| [ff57aaa](https://github.com/2471946656-crypto/OccLoop/tree/ff57aaae22c5cfcc14820d9d194563636ee80957/b45/arrow) | 72 个测试分片、全量逐项结果、并列结果与第二套数值实现 |
| [f577194](https://github.com/2471946656-crypto/OccLoop/tree/f5771949f42a8387fc3bcb49026fb3811f49a3b4/b45/arrow) | 像素重建、补充效应分解、隔离重建清单及小型推断包 |

开发阶段有 1,600 个拟合组、800 个选参组。T 每组两个世界，其他开发族各一个。拟合使用 2,240 份渐变曝光输入、20,160 个时刻的目标角速度。1,582 份含有对比信息的输入产生 2,814 对排序路径。选参使用另外 1,120 份输入。图像文件同时保存三种方案，拟合和选参程序在图像测量完成后只将渐变方案送入训练与选择。所有测试数据仅用于固定流程的评估和复核。

## 3. 原始数据和逐项结果

`design.npz` 保存双相机基础投影、窗口中心、积分网格、三种透过率表以及各分组的 `seed`、`keep` 和 `slot`。九种运动记为 T、Q、R、B、U、X、S、J、L。测试每族八个分片，每片 80 组。全库 102 个分片，共约 43.9 MB 的压缩文件。

| 文件或字段 | 解释 |
|---|---|
| `bank/test_Q_00.npz` 等 | `counts` 轴为组、曝光方案、世界、窗口、相机。曝光方案顺序为居中、渐变、错时矩形。T、Q 有两个世界，其余族只有一个。每张灰度图按行保留非零像素下标 `index` 和灰度 `pixels`，其余像素为零。 |
| `hom`、`width`、`polarity` | 各组两台相机的平面投影、九个窗口跨度与指令。居中曝光推断时指令必须改为全零。 |
| `actual`、`rotation`、`target`、`parameters`、`envelope`、`jitter` | 隐藏轨迹、替换量、训练或审计目标及仿真参数，不送入推断器。放行名单与故障标签也不进入推断。 |
| `T.npz` 到 `L.npz` | 各族 640 个测试组。前三轴为组、曝光方案、世界。`truth` 取 0 为原序、1 为交换，按入口与出口各自的实测横坐标排序。`keep` 对三种曝光和全部世界相同。 |
| `center`、`diff`、`info`、`reading` | 测得的位置、八种轴角差、质量指标和九种方向估计。方向最后一项为拟合结果。 |
| `cuts`、`mask`、`true_paths` | 24 条路径上用 `(cuts & 3) == 0` 判断保留。`mask` 的 0、1、2、3、4 分别表示空集、仅原序、仅交换、两解、输入不足。`true_paths` 记录满足真值容差的参考路径。 |
| `answers`、`routes` | 10 列身份结果，顺序见 [results.json](results.json) 的 `methods`。第一项为原有的删帧代价，只对后九项保存路径编号。 |
| `tied_answers.npz` | 每族一个数组，组 × 世界 × 63。仅渐变曝光。前 60 项按 [ties.json](ties.json) 排列，末三项依次为第一个拟合方向 DP、传统组投票、拟合方向组投票。 |

下面的短程序从原始分片无损取出同一 Q 组的三种曝光并检查镜像像素。解包后一个完整镜像分片约占 158 MiB。若只需一组，可直接调用 [b4514_examples.py](../../b4514_examples.py) 的 `sample`。

```python
import numpy as np
from b4514_grid import unpack

with np.load("b45/arrow/bank/test_Q_00.npz", allow_pickle=False) as bank:
    images = unpack(bank)
assert images.shape == (80, 3, 2, 9, 2, 120, 160)
for arm in range(3):
    print(np.count_nonzero(images[49, arm, 0] != images[49, arm, 1]))
```

该组居中、渐变、错时矩形的差异数应依次为 0、484、490。模型独立处理一个世界的九对图。并排比较只在审计中进行。

## 4. 隔离地重建登记试验

本机使用 Windows x64、Python 3.12.14、NumPy 2.5.5，单线程 BLAS 和 OpenMP。生成脚本沿用项目旧模块，其导入环境另有 opencv-python-headless 4.11.0.86、MuJoCo 4.2.0 和 Pillow 13.0.0。本轮使用 CPU 数值渲染。以下脚本从已有 Git 仓库提取最初公布结果时的源代码和三份基础设计文件，在临时目录复现。不复制模型、B45.14 的设计文件、测试图像或答案。两个旧版设计文件用于检查样本编号不重合。

在完整仓库根目录，把以下代码作为 Python 脚本执行。需要 Git 和上述提交历史。不要在已有测试分片的工作目录执行 `b4514_ties.py lock`，该步骤会拒绝测试后重锁。不要使用关闭断言的 Python 选项。

```python
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import io
import json
import os
import subprocess
import sys
import zipfile

base = Path("b45/arrow")
manifest = json.loads((base / "reproduction.json").read_bytes())
version = "ff57aaae22c5cfcc14820d9d194563636ee80957"
assert manifest["snapshot"] == version
designs = ["b45/design.npz", "b45/turns/design.npz", "b45/turns/guard/design.npz"]
archive = subprocess.check_output(
    ["git", "archive", "--format=zip", version, "*.py", *designs])
env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
with TemporaryDirectory() as folder:
    dest = Path(folder)
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        for name in z.namelist():
            if ("/" not in name and name.endswith(".py")) or name in designs:
                z.extract(name, dest)
    for step in manifest["steps"]:
        subprocess.run([sys.executable, *step.split()], cwd=dest, env=env, check=True)
    files = dest / base
    obtained = {p.relative_to(files).as_posix(): sha256(p.read_bytes()).hexdigest()
                for p in files.rglob("*") if p.is_file()}
    assert obtained == manifest["sha256"]
    print("byte-identical files", len(obtained))
```

实际依次执行以下步骤。定量复核以[重建清单](reproduction.json)记录的 SHA-256 为准。本机 118 份文件全部逐字节一致。不同架构、压缩实现、浮点库及依赖版本可能改变摘要，遇到差异应另行记录逐项偏差，不应据此更换样本或重新选择参数。

```sh
python b4514_grid.py
python b4514_bank.py fit select
python b4514_fit.py
python b4514_ties.py lock
python b4514_bank.py test
python b4514_score.py
python b4514_ties.py audit
python b4514_verify.py
```

## 5. 与原始实现分开的数值复核

以下命令在含有全部数据的当前版本副本中运行。`verify` 和 `sensor_check` 会写各自的报告，`effects` 只由已冻结的答案计算事后配对统计。测试不会生成新的研究组。单独重建样例、离线演示及便携包时使用最后四行。

```sh
python b4514_verify.py
python b4514_sensor_check.py
python b4514_effects.py
python -m unittest discover -s . -p "test_b45*.py"
python b4514_examples.py
python b4514_view.py
python b4514_quickcheck.py
python b4514_portable.py
```

| 检查 | 本机结果 |
|---|---|
| [从保存的图像复算](recheck.json) | 覆盖全部测试组，含未放行部分。190,080 对图像、506,880 条路径，复核 211,200 个方法答案及 443,520 个并列与投票答案。身份、路径与并列结果的差异数均为零。五项主要检验的精确尾部计数一致。 |
| [重建曝光积分](sensor_audit.json) | 从归档轨迹参数、标定和共享噪声种子，用时间矩重建 380,160 张测试图像。7,299,072,000 个灰度值无差异。 |
| [配对分解](effects.json) | 单独比较方向估计、路径排序、两类投票与跳过时刻方向。逐组计数与完整数据相符。 |
| 本机回归检查 | 136 项 B45 测试通过。解压后在临时目录运行，14 个单独输入与期望输出一致。 |

这些检查由同一项目在本机使用不同代码路径完成。共享相机与运动假设可能造成共同偏差，仍需外部复算或新的仿真分布验证。
