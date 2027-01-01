# B45.19c 公开复算

[主报告](README.md) · [预登记](plan.md) · [原理与相关工作](method.md) · [误差分解](diagnosis.md)

## 最小复算

只需 Python、NumPy 和三个文件。这三个文件共 286,689 字节，已在与仓库隔离的目录中单独跑通。分别下载[核对程序](../../../b4519c_quick.py)、[组级计数](groups.npz)及[配对比较](contrasts.csv)到同一目录，进入目录运行

```sh
python -B b4519c_quick.py .
```

脚本验证文件摘要，重建名单，按组重算 28 项净差、胜负、双侧精确符号检验和组自助区间。末尾增加 `--write` 可生成或核对[逐组计数](primary.csv)。每个组在六个选时器下各有一行。该程序只复核组级结果，不验证渲染和逐张图像。若在完整仓库根目录运行，可省略末尾的点。

## 封存顺序

1. [54d0c6b](https://github.com/zhegu-sky/OccLoop/commit/54d0c6b569f513c5ced1d35d3f3d334efdb27507) 先发布计划、故障分布、比较顺序、保护和通过标准。
2. [feb9d25](https://github.com/zhegu-sky/OccLoop/commit/feb9d25fcfbb24b8e40b1f48b6a25b6f83b1be0c) 在生成前发布[成像](../../../b4519c_motion.py)、[读出和时钟](../../../b4519c_policy.py)、[生成与封存](../../../b4519c_design.py)、[逐帧接口](../../../b4519c_live.py)、[评分](../../../b4519c_score.py)及[构造测试](../../../test_b4519c_trust.py)。未重新训练。使用[旧身份权重](../role/trained.json)和[旧选时参数](../risk/selector.json)。
3. [d6d7d01](https://github.com/zhegu-sky/OccLoop/commit/d6d7d01327032bfadf4b591434ed338ca86b52a2) 发布所有名单、仿真像素和评分前冻结的回答。评分前另行从远端检出 56 个文件，逐字节核对 87,540,692 字节。[封存清单](bound.json)的 SHA-256 为 `0274ed83d5158514de33d57521028d5e07220a83f903bc81968ae650c3d272b0`。
4. [f8b26fe](https://github.com/zhegu-sky/OccLoop/commit/f8b26fe3c2ec59a01648082bf277731fe5728fca) 发布组级计数、全部检验、独立实现、事后诊断和可重放输入。下界证明与混合条件下的判据见事前计划。[单对下界复核](certificate.csv)、[重加权](sensitivity.csv)、[错误转移](route.csv)和[逐帧示例](stream.json)均为解释性材料，未加入主检验。

## 完整重放

按[部分检出说明](../reproduction.md)获取本仓库，示例中的提交取第 4 项，保留 LF 行尾。从工作树根目录执行。以下采用 POSIX shell，依赖和数值环境同[上轮](../role/reproduction.md)。本次本机使用 Python 3.12.14、NumPy 2.5.5 和单线程 CPU。先运行检出脚本，目标必须是仓库以外的新目录。该脚本核对 49 个历史摘要，仅在能恢复原始摘要时给 11 个旧程序的最后一行补回一个回车字符，不修改源检出。保持 Python 断言启用。本轮在本机通过 555 项 B45 回归测试，并在从 GitHub 另行检出的文件上完成以下 15 项复算。

```sh
python -B b4518_checkout.py ../occloop-trust
cd ../occloop-trust
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
lock=0274ed83d5158514de33d57521028d5e07220a83f903bc81968ae650c3d272b0
python -B -m unittest -q test_b4519c_trust
python -B b4519c_quick.py --write
python -B b4519c_design.py verify --lock "$lock"
python -B b4519c_score.py --lock "$lock"
python -B b4519c_check.py --lock "$lock"
python -B b4519c_diagnose.py --lock "$lock"
python -B b4519c_certificate.py --lock "$lock"
python -B b4519c_ceiling.py --lock "$lock"
python -B b4519c_examples.py --lock "$lock"
python -B b4519c_live.py b45/timing/trust/IO.npz --method I --bit 0
python -B b4519c_live.py b45/timing/trust/IP.npz --method I --bit 1
python -B b4519c_live.py b45/timing/trust/A6O.npz --method A6 --bit 0
python -B b4519c_live.py b45/timing/trust/A6P.npz --method A6 --bit 1
python -B b4519c_live.py b45/timing/trust/harmI.npz --method I --bit 0
python -B b4519c_live.py b45/timing/trust/harmA.npz --method A6 --bit 1
```

- [全量核对](../../../b4519c_check.py)默认核验封存和审计摘要、名单与完整报告表。加 `--redo` 后重新从轨迹和成像积分核验每张图，按每台实收图重算身份路径、读出、时钟和像素冲突。旧模型使用前几轮的复算实现，新增时钟、偏转、组合读出及像素分组另行实现。这是同一项目内的交叉验证。
- 要从头生成，在另一工作树检出第 2 项，按同样方法准备。运行 `python -B b4519c_design.py make`。封存后拒绝覆盖。不同平台、数值库或压缩器版本可能改变最后几位或文件摘要。
- [分解程序](../../../b4519c_diagnose.py)统计每种排程下的真实分叉图数量、重加权和答案改变。[单对证据复核](../../../b4519c_certificate.py)检查交给网络的记录能否突破同图下界。[时刻上限核算](../../../b4519c_ceiling.py)对相同六对前缀做离线统一择优。[示例程序](../../../b4519c_examples.py)用 216 个序列比对六对前缀和两种回复下的逐帧结果。示例的选取条件写在代码里，不能用作频率估计。

## 文件和数组

|文件|内容|
|---|---|
|[design.npz](design.npz)|120 个实验组的 seed、固定放行 keep、反序曝光位置 flip|
|以 raw.npz 结尾的 18 片|每片 40 组。white 和 entry 是前缀。counts、index、pixels 是逐台稀疏图。link 由组、标定、曝光、来源和时刻映射到图。actual、offset 等用于复算，在线读出禁用|
|以 same.npz 或 cross.npz 结尾的 36 片|同一套图上的回答。same 枚举 OO、PP，cross 枚举 OP、PO。每片行顺序为组、标定、快门执行、来源组合、左右错检窗和世界，维度 40 × 2 × 2 × 2 × 4 × 4 × 2|
|[groups.npz](groups.npz)|loss 维度为 120 组 × 6 种运动与成像 × 4 种来源 × 2 种同窗关系 × 6 个时钟 × 18 个读出。bounds 跨来源和错检位置合并。索引名称和保护结果见 [summary.json](summary.json)|
|[results.csv](results.csv)、[layers.csv](layers.csv)|分运动、来源和同窗关系汇总。列名后缀 20 表示以 1/20 次为单位。layers 中四个读出列直接给错数。不同切片有交叠|
|[bounds.csv](bounds.csv)、[evidence.csv](evidence.csv)|精确像素类数、标签冲突、错数下界和按真实方向证据的错误数。witness_rows 计行，floor 计错误，不能直接相加|
|[safety.csv](safety.csv)、[audit.json](audit.json)|两种排程下的保护检查、全量独立程序复核及各分片的计数摘要|

时钟 014 选早，034 选晚。I 是原学习选时，Z 检查方向，D6 估计阶段，A6 比较冲突风险。读出中的 V 和 D 均无训练。Mix 按已收图决定在 V 与 Rnet 中选哪一个。示例只含灰度图、名义标定、时间、曝光宽度与极性。bit 参数是一次快门状态查询的回复。
