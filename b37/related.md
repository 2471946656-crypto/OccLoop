# B37 查新与可证伪边界

本轮检索 online change point、adaptive hazard、unlabelled concept drift、confidence distribution、tracking adaptive motion fusion 等方向的公开论文，未覆盖全部数据库和专利。下列内容是已有方法的定位，不是本机复现的结果。

|已有工作|已有机制|B37 的具体差异|
|---|---|---|
|[Adams 与 MacKay，Bayesian Online Changepoint Detection](https://arxiv.org/abs/0710.3742)|按时间递推最近变点以来的运行长度分布。|B37 不推断完整运行长度，用两个速度线索状态和三个固定切换率近似追踪环境。|
|[Wilson 等，Bayesian On-line Learning of the Hazard Rate in Change-Point Problems](https://pmc.ncbi.nlm.nih.gov/articles/PMC2966286/)|针对未知、可变化的切换率进行层级贝叶斯建模。|B37 用折扣后的预测证据给三个过滤器分配权重，输入未做似然校准，不能声称精确贝叶斯更新或首创自适应切换率。|
|[Sethi 与 Kantardzic，On the Reliable Detection of Concept Drift from Streaming Unlabeled Data](https://arxiv.org/abs/1704.00023)|用分类器不确定区域的样本密度识别漂移。|本轮监控两个冻结身份评分器的相对信任权重，分别统计告警和记忆对身份判定的影响。|
|[Dynamic Weighted Majority](https://www.jmlr.org/beta/papers/v8/kolter07a.html)|按预测表现调整专家权重并管理专家集合。|B37.2 在推理时只测量过去的权重能否预测当前权重，不读取真实身份或更新网络。预测分数的收益与身份收益不等价。|
|[MPMOT](https://www.mdpi.com/2313-433X/11/5/144)|在跟踪中自适应融合运动和外观信息。|本项目比较独立作业间的经验保留与快速遗忘，两个分支均基于同纹工件的双视角坐标。|

本轮较具体的贡献候选是将可控速度干预、同轨迹重排、连续物理参数漂移、方向报警与保留历史造成的纠错和误伤放在同一评测中。B36.2 已使用顺序对照，本轮增加连续插值、报警时延与历史价值检验。未找到足够证据认定首创。多速率方案在漂移和快速切换下没有稳定超过固定速率对照，预测收益分数也未证明能可靠反映真实身份收益。继续主张算法独特优势前，应在独立传感器与真实作业流中复核，并在相同误报约束下与标准在线变点检测器直接比较。
