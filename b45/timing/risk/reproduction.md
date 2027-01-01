# B45.19a 复算说明

[主报告](README.md) · [方法](method.md) · [两表错误下界](diagnosis.md) · [X 解析计数](proof.md)

## 固定版本

1. [问题、种子和 100 项检验](https://github.com/zhegu-sky/OccLoop/commit/aae40fcc45b2a6364df3781a5aad554ae63cfd34)。用历史 fit 图像和构造数据检查实现。
2. [权重、两套复核路径及补充几何对照](https://github.com/zhegu-sky/OccLoop/commit/7b82913b8a1833569853bdae139096fbde730650)。E6 和方向规则核对仅作描述。
3. [200 组双目图与两张表的回答](https://github.com/zhegu-sky/OccLoop/commit/919f62f023d210672adb8d1cfbb552e0c5e9391c)。30 个图像分片、30 个回答分片、一张固定名单和一份摘要清单。GitHub 副本按 62 个文件、60,513,095 字节核验后评分。
4. [原始结果、反例与审计输出](https://github.com/zhegu-sky/OccLoop/commit/0bb76ae079d86956a9d1ca200789b6053b1fa5bf)。包含评分后对两张表都错与第六对改变的检查。
5. [独立重建身份并逐组验证选时上限](https://github.com/zhegu-sky/OccLoop/commit/61c8bd49a97e5e20b5c0b72ffcc31852454fba2b)。只增加一个独立复算程序、三个测试和两张表。未改实验、读出、放行名单及推断性比较。

## 最小核对

从上面第 5 项提交的仓库根目录执行。保留 LF 换行和相对目录。以下两条只需 Python、NumPy、根目录的两个 ceiling 脚本和本目录的封存分片与统计数据。无需训练模型和重新渲染。

```sh
python -B b4519_ceiling.py
python -B -m unittest -q test_b4519_ceiling
```

[独立程序](../../../b4519_ceiling.py)从两端中心的唯一近邻重建两种身份对应，核对 20 毫米界和两张表的正确候选。对 J 取两表都错的指示量，对 I 选择的画面按 G、B、H、K、J、T、T2、E 重新算错数。再按原组、运动、替代和故障同时性对照原统计，E6 使用已公布的组计数。所用旧结果文件由固定摘要约束。默认逐字节比对已有输出，`--write` 只创建缺少的两张新表。

[ceiling_groups.csv](ceiling_groups.csv) 每行是一项试验、一个面板及一个组。both_wrong 为两张表都错的次数，can_rescue 为 I 错而另一张表正确的次数。列名以 _20 结尾的各读出错数乘过 20。[ceiling.csv](ceiling.csv) 的 excess20 等于 20 倍两表都错数减对应读出加权错数。floor_higher 计此差为正的组数。不能把不同试验、All 与 S 或 A 的行相加扩大样本量。

## 从公开副本重放全流程

参考[上游依赖与部分检出方法](../reproduction.md)，将其示例使用的历史版本替换为上面的版本 4 或 5。这里使用本机 Python 3.12.14、NumPy 2.5.5 和原项目 CPU 环境。启用断言，按顺序执行。下列为 POSIX shell 写法。第一条命令在仓库外创建新的工作目录。它校验 49 个历史文件，只有末尾增加一个回车即可精确恢复原摘要时才恢复该字符，不改原检出目录。

```sh
python -B b4518_checkout.py ../occloop-risk
cd ../occloop-risk
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
lock=63bf0b18a50d391342108ae967323374d3a292e5e17b61e38849f3b8869c2865
python -B -m unittest -q test_b4519 test_b4519_eval test_b4519_evidence
python -B b4519_design.py verify --lock "$lock"
python -B b4519_score.py --lock "$lock"
python -B b4519_template.py --lock "$lock"
python -B b4519_check.py --lock "$lock"
python -B b4519_witness.py --lock "$lock"
python -B b4519_live.py b45/timing/risk/example_F.npz --bit 0
python -B b4519_live.py b45/timing/risk/example_C.npz --bit 1
python -B b4519_shift.py --lock "$lock"
python -B b4519_live.py b45/timing/risk/shift_D.npz --bit 0
python -B b4519_live.py b45/timing/risk/shift_C.npz --bit 0
python -B b4519_view.py --lock "$lock"
python -B b4519_fit.py repeat
```

评分、补充控制和示例脚本遇到已有文件会核对内容。审计命令默认重算统计并检查已完成的审计分片与合计。要全部重建光学、物理及决策路径，可给审计命令追加 `--redo`。若从生成前重做，另取版本 2，准备独立工作目录后运行 `python -B b4519_design.py make`。已封存目录拒绝覆盖。不同数值库和压缩格式可能影响逐字节结果。

## 已核对的内容

在本地完成 30 个分片的独立光学及决策审计。版本 4 从 GitHub 获取后，在含 1,942 个文件的独立工作副本中还原 11 个历史文件的末行回车，上述 13 条复算与示例命令均通过，含 15 项专项测试。仅核对已完成的全像素审计记录，没有在副本再次渲染。用原 fit 图像复算得到的选时器摘要为 `7b3cb4d429dd7d497026483770e966cf64dc006feba9706015e83d98e87ba0ee`，与采样前权重一致。

版本 5 在单独的 GitHub 检出目录使用原生 NumPy 路径重新生成内存结果，108 行总表与 2,160 行逐组记录逐字节一致，三项新增单元测试通过。本机全部 536 项 B45 回归测试通过。这些都是项目内复核，仍使用同一批模拟输入。

## 逐帧接口与数据索引

- [接收器](../../../b4519_live.py)先用 hom 初始化，再按已选时刻逐对传入 gray、width、polarity 和 times 中对应的时间。每对两张 120 × 160 灰度图。输入六对时返回时刻选择和两列代价差，输入九对后还有候选、H/K/J 的强判与 J 原始偏好。示例中的 bit 为快门上报值，J 忽略该位但仍按一次计费。下载 [comparison.html](https://github.com/zhegu-sky/OccLoop/raw/main/b45/timing/risk/comparison.html) 可离线逐对对照，取消放大即可查看完整画面。
- [名单](design.npz)的 seed、keep、flip 为组号、放行位、反序时的序位。[清单](bound.json)记录程序、权重、输入和回答的 SHA-256。每个运动成像条件各五片，每片 40 组。
- raw 沿用[上游格式](../dual/reproduction.md)。link 依次按组、标定、曝光顺序、来源、时刻索引。来源 0、1 为干净世界，2、3 为各自偏转后的世界，4、5 为干净副本。Y 的错误侧取另一世界带偏转的版本。offset 为四窗偏角，actual 只给评估端。index、pixels、counts 为稀疏像素。
- out 按 (40, 2, 2, 2, 4, 4, 2) 展平，依次为组、标定、执行、X/Y、左故障窗、右故障窗、世界。窗口依次为 a、b、d、e。choice 的 0 为早拍，1 为晚拍。turn 是第六对的相对转角，delta 依次记录 I 与 Full 的两项代价差。policies 依次按行、动作、读出和上报位排列。顺序见[摘要](summary.json)。
- [组统计](groups.npz)的 loss 按组、F/D/C/FT/DT/CT、X/Y、S/A、时钟和读出排列。分组上下界按组、D/C 试验、X/Y 及相应时钟或代价列排列，已合并两种成像。[补充模板](template_groups.npz)与[配对分解](decomposition.npz)另存。
- [主表](results.csv)的 expected20 是正确上报和错误上报按 19 比 1 加权的错数。fallback 是 G 和 B 因融合无解而回退 T2 的次数，fallback20 为对应错数的二十倍，dual 为保留双候选的次数。[J 风险表](risk.csv)保留高分计数及保护前判断。[分运动表](motion.csv)可分开看各运动与成像。
- [检验表](contrasts.csv)的 net20、lower20、upper20 同样使用二十倍单位。普通错认和高分错误用每百次判断的差，合成代价用每百次判断的代价差。正值有利于 I + J。20,000 次组自助在同一条件内重采样 180 个组，两端采用从 1 计数的第 500 和第 19,500 项。另一实现以组出现频次复核。符号检验排除平局，区间未作多重比较校正。
- [保护统计](safety.csv)分别列出全部和放行组。两张表都核对，路径实例不能当独立样本。[审计](audit.json)和[逐帧回放](stream.json)提供对应数量。
