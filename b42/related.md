# B42 相关工作与可检验差异

**按两种方案的预期损失差选择动作已有明确先例。** [Jitkrittum 等，NeurIPS 2023，命题 3.1](https://papers.nips.cc/paper_files/paper/2023/file/1f09e1ee5035a4c3fe38a5681cae5815-Paper-Conference.pdf) 给出双分类器级联的最优分派规则。当后一级提高正确率的幅度超过调用成本时转交。该工作也讨论了只用前一级置信度在分布变化下的局限。

按 [B42 方案](plan.md)，两种动作均额外采集两对双相机图像，区别在第二次的时刻。用 L₅、L₆ 表示共享动态规划下两个时刻的身份排列判错指示，测量失败也计错。给定决策前可见信息，期望收益 E[L₅ − L₆] 等于换时改对的概率减去换时误伤的概率。它和 [B40](../b40/README.md) 的双向预测有相同的决策目标。B42 直接拟合差值，并仅对 B40.2 已提议的换时进行复查，因此也会漏掉原策略未提议的有益换时。等观测次数尚未验证等待时延或能耗相等。

|原始论文|已有方法|与本轮的区别|
|---|---|---|
|[Mozannar 与 Sontag，ICML 2020](https://proceedings.mlr.press/v119/mozannar20b.html)|把预测与转交专家的问题化为代价敏感学习。|本轮固定关联算法，选择未来的取图时刻，两种动作会产生不同的观测。|
|[Narasimhan 等，NeurIPS 2022](https://papers.nips.cc/paper_files/paper/2022/hash/bc8f76d9caadd48f77025b1c889d2e2d-Abstract-Conference.html)|冻结基础模型后学习何时转交，比较基础错误概率与专家代价。|冻结 B40.2 后再学习撤销换时，属于已有的事后分派思路。两种动作的损失由同场景配对仿真提供。|
|[Corbière 等，NeurIPS 2019](https://papers.nips.cc/paper_files/paper/2019/hash/757f843a169cc678064d9530d12a1881-Abstract.html)|训练辅助模型估计真实类别概率，用来预测分类或分割失败。|单独判断动作 6 是否出错仍不足以决定回退。若动作 5 也出错，回退不会减少错误。|
|[Song 等，WACV 2020](https://openaccess.thecvf.com/content_WACV_2020/papers/Song_Adaptive_Aggregation_of_Arbitrary_Online_Trackers_with_a_Regret_Bound_WACV_2020_paper.pdf)|从离线跟踪器获得延迟反馈，在线调整多跟踪器的权重。|本轮运行时只使用决策前运动统计量，无跟踪器提供事后纠错反馈。|
|[Daniely 等，ICML 2015](https://proceedings.mlr.press/v37/daniely15.html)|用各时间区间内与最优方案的损失差衡量在线适应能力。|应分开检查切换初期和稳定期的表现。固定长度的重放实验无法提供任意区间的理论保证。|

## 如何判定贡献

相较 [B41](../b41/README.md)，值得检验的是在同一成像流程中，仅改变运动相位，并将每次只可看到一种轨迹的短期历史与配对反事实监督结合。若相对同数据训练的几何树无稳定改善，无法证明学习策略的比较优势。若去掉历史后效果相当，无法归因于短期记忆。若同等次数随机撤销也取得相近净收益，还须区分减少换时和准确找出有害换时。固定四场景切换仍可能让模型利用周期性，跨间隔重放与非周期独立测试的证据强度不同。

以上为针对性查新，未复现外部论文系统，未做穷尽数据库或专利检索。论文方法、仿真对照设计和本机实测结果应分开陈述。

## B42.2 和 B42.3 的关联代价

[Schulter 等，Deep Network Flow for Multi-Object Tracking，CVPR 2017](https://openaccess.thecvf.com/content_cvpr_2017/papers/Schulter_Deep_Network_Flow_CVPR_2017_paper.pdf) 已研究以端到端方法学习多目标关联代价，文中也讨论了在手工特征上使用线性代价。不能将学习轨迹代价本身作为首创点。这里对三件匿名目标的六种出口排列分别汇总 36 条内部关联路径，用出口排列监督 11 个共享非负代价系数。候选贡献限于受控设置下对感知缺失和身份推断的分解、固定相机预算、配对运动干预及跨运动生成器复验。硬最小值与路径边缘化表现相近。相位规则在部分测试追平或反超，尚不能声称结构领先，也没有复现论文系统。
