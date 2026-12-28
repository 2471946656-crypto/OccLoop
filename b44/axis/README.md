# B44-DP · 以强化动态规划为初判的多假设纠错

[结果及局限](report.md) · [原始数据](results.json) · [离线交互页](explore.html) · [事前方案](../plan_dp.md) · [冻结记录](freeze.md) · [历史诊断](diagnostic.json) · [误伤归因](intervention/README.md) · [精确位置替换](position/README.md) · [相关工作](related.md) · [同输入目标函数对照](contrast/README.md) · [时间反向复核及其上界](reverse/README.md) · [CPU 推理](../edge/README.md) · [独立精确复核](recheck.md) · [下载纯 NumPy 复核包](https://github.com/2471946656-crypto/OccLoop/raw/main/b44/OccLoop-B44-evidence.zip)

## 先看一个工件组

下载 [explore.html](https://github.com/2471946656-crypto/OccLoop/raw/main/b44/axis/explore.html) 后用浏览器直接打开。页面自带测量数据，无需外部服务。上半页可切换 11 个数据范围和 153 个对照，包含 144 项主比较、7 项机制比较、另两次初始化。下半页固定为强 DP 初判，对照六个案例的双相机图像和真实出口排列。示例按类别从原名单中取首例。浏览器展示的图为无损灰度序列，不提供真值给模型。

例如 run048 第 7 行、第 0 版，种子 78004870，出口应对应入口 [3, 2, 1]，强 DP 给对了。模型估计改为 [2, 3, 1] 能救回的概率约为 82%，误伤概率约为 18%，最终误伤。它是记录中的一个例子，是否普遍要看[汇总检验](report.md)。

## 方案实现

1. [双相机成像](../../b446_bank.py)沿用 V003 的平面投影及之前的中心提取、实例分离和噪声设置。每组有三件无身份标识的同形工件。常规入口、出口按横向顺序编号，两次窗口内部观测各自匿名。三处排列各有 6 种选择，共 216 条分配。每个策略对六种出口排列给出分数。
2. 以[上一轮 16 路](../history/README.md)为起点。第 17 路为[各向异性 DP](../../b446_dev.py)，给纵向坐标乘以 √3 后执行[两步动态规划](../../b41_dp.py)，等价于将纵向平方项乘以 3。与原五帧拟合 DP 共用同一测量。各策略的顺序与温度在 [candidates.json](candidates.json)。在 B44.5 原模型中直接加入一条时，沿用原来的策略评分权重和有界修正逻辑。其输出键为 inserted。
3. [新模型](../../b446_model.py)固定以第 17 路作初判。将所有策略首选的不同排列合并为可用集合。每个排列的 35 维信号由相对各策略最高分的温度缩放差经反双曲正弦变换、各路六分类概率和首选比例组成。网络不接收类别序号，各排列使用相同参数。相同建议只作一次决策比较，多路支持仍会进入特征。
4. [点集统计](../../b446_features.py)来自两次无序内部测量。外部帧的质心和平均速度给出三次插值参照。计算横向质心偏移、两次偏移的绝对均值与差值、横纵方差和协方差及其变化。当前 16 个量加上过去的一阶矩、二阶原点矩和预热值共 49 维。历史初始为零，按 0.125 更新，缺测跳过。工单先判定再更新，不用出口身份反馈。
5. 两个排列的特征和 49 维上下文组成 119 维输入，经过 32 和 16 个 SiLU 隐藏单元，预测误伤、两者都错、救回三种互斥后果。训练对同一组的不同替代项分摊权重，比较方向正反都计算。预测交换两侧并将两次分数对齐取平均。令 s(a,b) 为将初判 a 改成 b 的救回概率减误伤概率，经此对称化有 s(a,b) = −s(b,a)。选择严格正收益的最高分建议，否则保留 a。这只保证交换比较方向时符号一致，不保证概率准确或所有建议间的全局排序传递性。
6. [训练清单](development.json)含 65,280 个历史工件组，按完整数据流划分，20 个旧运动族在拟合和选择时等权，只用首版测量。训练 536 流，选择 144 流，另留 136 流未用于本次选轮次。此前轮次曾用过部分旧数据。主权重见 [axis.pt](axis.pt) 与 [axis.json](axis.json)。验证样本未用于本次新规律计分。

## 文件索引

- [design.npz](design.npz)先于新图像锁定种子、取图时序、统一名单与切换映射。每流 80 个独立组，预抽 72 个放行。run000–023、024–047、048–071、072–095 分别对应位置相关横向偏移、整体开合、倾斜分流合流、变速接力。096–127 各 8 流复测饱和驱动、非对称台面偏移、组内旋转、带限横向扰动。每个 run 分片含种子、名单、出口真值、形状、原始像素、投影矩阵、轨迹参数、动力约束、噪声信息和提取值。
- frames 为 80 × 15 × 2 × 120 × 160。前 10 对是外部图，后 5 对为内部首次取图与第二次取图的四个成像版本。每次只有 12 对图。四版各自维护独立历史。每流所有工单都按顺序接收，放行名单只用于事后计分。将一条流的单个工件组单独传给空白模型，不能复现该组在历史状态下的分数。
- [stable.npz](stable.npz) 保存 128 流，[switched.npz](switched.npz)只含前 96 流。两套输出均按来源索引，切换时对四族同序号的流在每个时刻循环轮换输入，计分前映回原位。类别 0 到 5 按入口 [1,2,3] 的字典序全排列。某种排列若是至少一路的首选，对应的 offers 为真。offers16 排除新增 DP。outcomes 最后两维为 6 种建议与 3 类后果，按误伤、两者都错、救回排列。仅当该排列可用且不同于初判时才有比较含义。−1 表示缺测。
- [稳定顺序逐次 CSV](stable_jobs.csv) · [稳定逐流错数](stable_streams.csv) · [逐组切换逐次 CSV](switched_jobs.csv) · [切换逐流错数](switched_streams.csv)。逐流计分按原始来源。每张逐次表保留行号、种子、四版编号、名单、真值、若干策略的选择与实际改判的预测值。全部方法均在 NPZ。所有区间、检验、额外策略和消融见 [results.json](results.json)。[audit.json](audit.json) 单列候选覆盖与改判分档，属于事后解释。
- [计分](../../b446.py)的 metrics 相对 axis，saved 为对照减主方法，依次为差值、1.25% 和 98.75% 分位。replication 独立比较直接扩充策略的两个版本与各自的旧版，正值为扩充后少错。每项以完整数据流为单位重采样 10,000 次，新旧总体按族分层。切换试验按 24 个四流块抽样。单侧检验按相同单位交换两种方法，超过 16 个单位用 99,999 次加一校正，其他穷举。三个预设检验组各自作 Holm 校正，子集不与总体合并。

## 复现步骤

已有仓库和 B43 Python 研究环境时，直接核对存档。运行目录为 OccLoop 根目录。

~~~sh
python -m unittest -q test_b446 test_b446_intervention test_b446_explore test_b446_position test_b446_contrast
python b44/edge/test_edge.py
python b44/edge/check_axis.py
~~~

若要重建，建议使用单独副本。前三条只用于重建前轮本地缓存。已有对应缓存时可以跳过。只有明确重绘时才加 --overwrite，否则保留已有分片。主结果不得与单独的事后诊断合并。

~~~sh
python b444_dev.py
python b445_dev.py
python b445.py
python b446_dev.py
python b446_model.py
python b446_diagnostic.py
python b446_bank.py lock
python -m unittest -q test_b446.Structure
python b446_bank.py render --workers 3 --overwrite
python b446.py
python b446_audit.py
python b44/axis/recheck.py --record
python b446_intervention.py --overwrite
python b446_mechanism.py
python b446_explore.py
python b446_examples.py
python b446_export.py
python b446_position.py
python b446_contrast_fit.py
python b446_contrast.py
python b44/edge/check_axis.py
python b44/edge/latency.py --axis
python b44/edge/latency.py --anisodp
python b444_package.py
python b446_package.py
~~~

[完整测试](../../test_b446.py) · [干预核查](../../test_b446_intervention.py) · [离线显示核查](../../test_b446_explore.py) · [无需研究环境的示例](../edge/README.md)
