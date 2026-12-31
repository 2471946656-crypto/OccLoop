# B45.18b 复算说明

[试验报告](README.md) · [预先登记](plan.md) · [流式输入](receiver.md) · [指标口径](#如何读原始数据)

## 封存顺序

1. [89f0364 预先登记](https://github.com/zhegu-sky/OccLoop/commit/89f036491a13534a638ce2b1b58cfcb5e4437093)固定了 58 项比较、网络、训练和样本生成程序。
2. [f172b40 权重与验证程序](https://github.com/zhegu-sky/OccLoop/commit/f172b4017f7a2eb639ec51ffd71a78e3f8dff8da)在新增评估图像之前公开。K 与 J 各有 1,377 个神经网络参数，包括偏置。K 的额外三列恒为零，这三行输入权重不影响输出。两者共用训练集的 480 组、样本排列、初始值和训练轮数。保存的岭回归系数不参与判定。
3. [d6a9bf3 评估数据封存](https://github.com/zhegu-sky/OccLoop/commit/d6a9bf36d39beceb9545af6e09dab356f343b1dc)包含 400 组设计、40 个原始分片、40 个条件回答分片和哈希清单。评分从这里开始。
4. [7342bcf 结果和交叉核验](https://github.com/zhegu-sky/OccLoop/commit/7342bcfec9a9f43d96422d979bfe1c955e8cdbdc)包含分组数据、表格、内部独立实现核验和可单独使用的流式示例。

## 在新目录复算

当前工作只用本机 CPU。按[上游检出说明](../reproduction.md)准备 Python、依赖和 LF 换行的公开文件，获取第 4 项提交 `7342bcfec9a9f43d96422d979bfe1c955e8cdbdc`。保持所列的历史输入文件。先在该版本仓库根目录运行第一条命令，再进入它建立的新目录。示例采用 POSIX shell。

```sh
python -B b4518_checkout.py ../occloop-dual
cd ../occloop-dual
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
weights=d05a6f45b25a8e6b0a3341c89f2c256bf9a485e0d9ecfbca69275c39b6bad8e5
lock=9b1bced7ff7c64a5a3cde0f202070b7c5c02494be84da3416f7168b252ee4173
python -B -m unittest -q test_b4518d test_b4518d_stream
python -B b4518d_design.py verify --weights "$weights"
python -B b4518d_score.py --lock "$lock"
python -B b4518d_check.py --lock "$lock"
python -B b4518d_cross.py --lock "$lock"
python -B b4518d_errors.py --lock "$lock"
python -B b4518d_stream.py --lock "$lock"
python -B b4518d_view.py --lock "$lock"
python -B b4518d_audit.py --lock "$lock"
python -B b45/timing/dual/observer.py b45/timing/dual/sync.npz --bit 0
python -B b45/timing/dual/observer.py b45/timing/dual/split0.npz --bit 0
python -B b45/timing/dual/observer.py b45/timing/dual/split1.npz --bit 1
```

评分、统计、诊断、流式和示例页生成命令会重新计算并与已有文件比较。审计命令默认核对已完成分片的标识和汇总，在缺少分片时计算该分片。用下列两条较慢的命令分别强制从像素重算全部审计、从原 fit 数据复训网络并与已有文件比较。运行不同程序前先等待上一条命令结束。

```sh
python -B b4518d_audit.py --lock "$lock" --redo
python -B b4518d_fit.py repeat
```

若要重新渲染，请另取第 2 项的提交，同样运行 b4518_checkout.py 建立空白工作副本。此时 dual 目录只有预先登记与权重。在新目录运行 `python -B b4518d_design.py make --weights "$weights"`。如需重新生成权重，则从第 1 项提交新建独立副本并运行 `python -B b4518d_fit.py train`。这些操作都不要求覆盖公开数据。不同设备与数学库可能有浮点末位差异，需比较差异来源，不能把本机字节一致视为跨平台保证。

## 已做的公开复算

从 GitHub 独立检出的公开文件中建立工作副本。大文件整批检出遇到连接中断，随后按固定提交逐个读取缺少的文件，对照独立获取的 Git 树检验对象标识，再核对本地与检出内容。封存提交变动的 88 个文件共 83,935,472 字节，逐字节一致。检出工具检查 1,696 个公开文件，核对 49 个历史依赖，并按旧摘要恢复其中 11 个文件末尾的回车。

在禁止向工作副本写入的检查下，先运行前 12 条 Python 验证命令，再做一次完整复训。10 项专门测试、重新打分、组级统计、错误分解、1,600 段流式回放、交互页生成核对、已完成审计分片复查、三条示例和 K、J 权重比对均通过。逐像素完整审计已在原工作目录执行，公开副本使用已完成的审计分片。B45 系列本机回归在此阶段通过 507 项。

## 如何读原始数据

- [预排组号](design.npz)的 seed、keep、flip 指定组号、是否固定放行、若有反序则反序发生在第几次后续拍摄。keep 与故障时刻和模型输出无关。用 `np.load(path, allow_pickle=False)` 读取数值数组。
- [封存清单](bound.json)记录输入和代码的 SHA-256。每种 F、D、FT、DT 有十个分片，各覆盖连续的 40 组。前缀 F、D 分别指早分叉、晚分叉，T 指附加成像退化。沿用[上轮入口停转](../pause/README.md)，D 和 DT 的 raw 文件保留正常入口 entry 以供光学验证，实际输入改用 stop。
- raw 里的 white、入口和标定参数沿用[B45.18](../method.md)。后续图按 counts、index、pixels 无损保存，空白像素为零。link 用组内行、标定、是否反序、来源、物理时刻选择一对相机图像。每一侧只提取选中底片里该台的像素，不能把一对的地址直接当成单侧图像相等的依据。保留的四类来源依次为两个世界、随机替代、拟态替代，旧诊断来源 4 和 5 未用于读出。
- out 的一行对应按 C 顺序展平的 `(40, 2, 2, 2, 4, 4, 2)`。轴为组内行、标定、执行、R 或 M、左故障窗、右故障窗、世界。左右索引在 0 到 3，依次对应 0.375、0.75、1.25、1.625 秒。同一索引为 S，不同为 A。choice 逐行给出 014、034、U、Phase、C、V 六个时钟的选择，0 为拍 0.75 秒，1 为拍 1.25 秒。
- lookup 按实际排程、行、四次后续拍摄给出 key 的地址。key 每行两个索引，对应左右相机的来源底片。tail 和 each 分别是融合和分台位置。native 与 separate 是原融合和两台的身份掩码，mask 是共用保护结果。掩码 1 只保留身份 0，2 只保留身份 1，3 同时保留两个。alarm 为保护冲突或不可用。raw 排名和 policies 保护后结果的轴为行、实际排程、G/B/H/K/J/T/T2/E、上报 0 或 1。address 为上报的后续拍摄序号减一。候选只对应入口检测顺序与出口检测顺序的关系，世界编号不能直接当真值。
- [组级表](groups.npz)以组、R/M、S/A、时钟、读出排列，标量项省略读出轴。loss 和 expected20 的单位为二十分之一次错认，即正确上报条件下的错认数乘 19 加错误上报条件下的错认数。twins 按相反身份的配对统计。所有统计都先按组归并，不能把重复拍摄、互换左右或对照算法当作独立样本。
- [主表](results.csv)的 fallback 为原融合几何无可用路径而需给 G 和 B 切换至 T2 的记录数。fallback20 是各读出在这批记录上的错误总量。original20 仅在原融合判定可用时统计 G、B、H 的原答案。原系统在无解记录上没有答案，不能把此列除以全部样本。fused_excluded 包括空集及非空却误排正确身份，后者单列 forced_false。hits 指两台都拍到了各自的故障窗，未要求同一时刻。
- [58 项比较](contrasts.csv)每行以 control、reference、against 指定对照，以 panel、clock、reader 指定待验项。正值有利于待验项。S 行在配对运算中乘三以统一分母。两套实现复算每项的整数差、整组抽样分布摘要、符号检验、判定与原始百分比。[安全表](safety.csv)分别列出全部和放行组，在两张排程上枚举，不按采用它们的时钟重复计数。
- [按工况拆解](strata.csv)含两种分叉、两种成像、两种标定和两种执行的边际切片，切片相互重叠。before20 与 after20 比较共同保护前后，不能撤销 G、B 排名时已用过的内部融合筛选。[像素变化](pixel_changes.csv)逐台对照同一世界本来会看到的图像。[故障时刻交换](movement.csv)与[独立均匀时刻混合](independent.csv)只作解释，未参与选参。
- [错误重合](overlap.csv)统计相同输入上 J 与 E 各自的失误，并核对 K 与 J 的双向变化。two_times 统计排程覆盖两个潜在分叉时间的判断数。[强制排序的原始置信度](confidence.csv)只针对 U 和保护前的 H、K、J。将读出边际绝对值送入 sigmoid 得到偏好类的分数，high 为不低于 0.95 的记录数，high_wrong 为其中判断错误数。这是事后诊断，未据此改变放行条件或训练。Brier 和自然对数损失也基于投影到物理集合之前的原始分数。

## 交叉检查边界

[几何和图像复核](../../../b4518d_audit.py)用前序阶段的独立光学实现重建底片。停转 D 的曝光九个位置与重建的 F 入口逐一核对。再从密集灰度图、复数轴方向和特征值分解复算测量、时钟、几何候选、神经网络与传统判定。分台路径用逐条枚举交叉检查。模板用各时刻的解析值复核。核对每个生成行两张排程、两种上报下的答案及组级损失。重复的单台轨迹或完整输入可缓存相同计算。统计学的独立单位仍然是组。[表格复核](../../../b4518d_check.py)另以抽样次数矩阵重算重采样分布。这些都属于同一项目的内部复核，没有外部实验室参与。
