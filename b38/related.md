# B38 查新与创新检验

本轮检索多目标跟踪、前后向一致性、后续观测、伪标签与记忆漂移。以下为公开论文提出的方向，不代表本机复现论文结果。

|相关工作|相近机制|B38 的具体差别|
|---|---|---|
|[Unsupervised Learning of Accurate Siamese Tracking，CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/papers/Shen_Unsupervised_Learning_of_Accurate_Siamese_Tracking_CVPR_2022_paper.pdf)|借助前后向跟踪一致性构造自监督信号。|这里以此前未输入的遮挡区双目时间点做物理指派，给历史分支和无历史分支的预测分配收益，不更新网络参数。|
|[Once Detected, Never Lost，ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Fan_Once_Detected_Never_Lost_Surpassing_Human_Performance_in_Offline_LiDAR_ICCV_2023_paper.pdf)|利用双向多目标跟踪和轨迹级信息改进离线检测。|这里分开核算首次身份判断、追加观测后的修正及下一作业的历史隔离，在线首次决策不能使用当前作业的复核图像。|
|[Reliable correlation tracking via dual-memory selection model](https://www.sciencedirect.com/science/article/pii/S0020025520300177)|依据可信性选择跟踪记忆以控制漂移。|本项目在相同输入下保存两套预测，按延迟几何结果对两种决策事后计分，持续净误伤时隔离历史。|

可复用的贡献候选是配对记账和可辨识性对照。单独记录正确被改错、错误被改对、错误被换成另一种错误，并用六排列同像场景检验后续画面是否携带身份信息。两套决策共享运动模型与相机校准，不能把伪标签当作独立真值，也没有对动作改变环境的情形做因果识别。

当前额外画面上的传统动态规划已能解释标准条件的全部复核收益，残缺观测时联合动态规划显著更好。没有证据证明本轮审查规则或模型在相同预算下具有独立算法优势。公开检索未覆盖全部专利与论文，不支持首创声明。
