# B45.18 · 选时与可辨识性的近邻工作

2026-12-31，针对具体主张查新。检索组合包括 multi-target identity management、sensor scheduling、adaptive frame rate tracking、occlusion identity disambiguation、equivalence class determination、cost-sensitive classification reductions、query-driven tracking 和 pose ambiguity。下列文献用于确定贡献边界。没有找到完全相同的实验设计，检索范围不足以判定世界首创。

| 已有工作 | 已经覆盖的思路 | 本轮应区别验证的部分 |
|---|---|---|
| [Zhang 和 Hwang，European Journal of Control，2020](https://doi.org/10.1016/j.ejcon.2020.01.004) | 用主传感器跟踪，调度辅助传感器解决多目标身份问题，以信息量设计优化目标。此项依据[出版页摘要和检索摘录](https://www.sciencedirect.com/science/article/pii/S0947358019303036)。 | 这里没有可读出身份的辅助传感器。两台相机同步工作，额外一位只报告快门执行状态。要专门比较触发时间。 |
| [Tang 等，FlexTrack，2026 预印本](https://arxiv.org/abs/2612.26504) | 根据跟踪状态在线改变多路视频的源端采样频率。 | 固定总帧数和结束时刻，只改变三个内点中的一个。测量相反身份能否产生相同的整段输入。 |
| [Morton、Douillard 和 Underwood，ICRA 2013](https://www-personal.acfr.usyd.edu.au/p.morton/media/Morton2013_icra.pdf) | 用事件图保留目标合并、分离后的关联歧义，并能利用后续外观信息判定身份。 | 此处同形、无标记，出口没有可读外观线索。物理保留与强制作答仍然分开。 |
| [Johns、Leutenegger 和 Davison，2016](https://arxiv.org/abs/1605.08359) | 对图像序列作成对分类，再训练网络由已见图像预测下一视角。 | 本轮的“对”是出口身份相反的模拟世界。相机不移动，操作变量是触发时刻。 |
| [Gadgil、Covert 和 Lee，2023，2024 年修订](https://arxiv.org/abs/2306.03301) | 在给定已知输入的条件下估计互信息，按预算顺序选择特征。 | 这里的代价是对指定同噪声身份配对的判别损失，未估计全体身份的条件互信息。 |
| [Golovin、Krause 和 Ray，NeurIPS 2010](https://arxiv.org/abs/1010.3091) | EC² 用观测排除跨类别假设边，在有噪声的测试中区分等价类。[原文的 EC² 算法](https://www.cs.cmu.edu/~dgolovin/papers/nips10.pdf) | 本轮只在一个同噪声、同场景、相反出口的配对上计算是否分离，再学习一步选时。没有对所有可能轨迹或全部假设后验做优化，也未继承原方法的近似保证。 |
| [Beygelzimer 等，ICML 2005](https://icml.cc/Conferences/2005/proceedings/papers/007_Error_BeygelzimerEtAl.pdf) | Weighted All-Pairs 把不同代价的选择转为有权二分类。 | 两动作二值同图损失下，代价相等的比较权重为零。只训练能改变结果的样本是这一思想的特例。需与同输入的分叉分类对照，才能评估特定代价是否带来增量。 |
| [Langford 和 Zadrozny，ICML 2005](https://icml.cc/Conferences/2005/proceedings/papers/060_Relating_LangfordZadrozny.pdf) | 把策略性能与动作的相对损失、分类性能联系起来。 | 本轮两个备选拍摄动作均可在训练时反事实重放，只有一次控制机会。没有解决任意多步的长期回报问题。 |
| [Bastani 等，MIRIS，SIGMOD 2020](https://favyen.com/miris-sigmod.pdf) | 为视频库中的目标轨迹查询按需提高处理帧率，以降低查询开销。 | 这里在第六对图到达后就要选择尚未发生的曝光。未选中的时刻不能在事后取回。 |
| [Manhardt 等，ICCV 2019](https://arxiv.org/abs/1812.00287) | 处理对称、遮挡和重复纹理带来的单图位姿与类别歧义，保留多个可能结果。 | 这里的歧义来自两条可行运动产生相同双目序列。终点是出口身份，同一对的两个真值互为相反，另查是否误删真值。 |
| [Morrison 等，ICRA 2019](https://arxiv.org/abs/1809.08564) | 按抓取位姿的估计分布在线选择更有信息的视角，减少杂乱遮挡带来的不确定性。 | 本轮相机固定，预算相同，改变触发时间。尚未用机械臂或实物验证。 |

## 可以受检验的组合贡献

- 用同一对物理可行的相反身份，固定传感器扰动和物理遮挡时刻，穿过完整成像与时间编码链，先比较两张时刻表会不会产生逐像素相同的输入。这个代价无需用某个特定解码器的错误代替。
- 在公共第六对图之后做一次真实可执行的二选一。每条备选路径都有同样数量和持续时间的拍摄。可以分别与旧选择、同图像特征的阶段分类、双阈值规则和所有十种固定排程比较。
- 将同图率、强制识别错误、物理候选误排分开。对同图的相反身份，任何看同一输入、得到同样查询分布的分类器，在等权配对中平均至少错一半。该下界只覆盖构造出的配对。其他难分的图像可能也有不可约错误。

## 应当收缩的主张

1. 与 Rule 或 Phase 难分时，无法单独主张监督方式优越。与 H 的最佳其他排程难分或落后时，不能把 H 对传统解码器的优势归因于选时。
2. 新读出使用重新训练的仿真标签，G、B、P 冻结。要同时比较同训练样本的 K，并列出旧读出换排程后的效果。同预算指在线观测，不表示训练成本、推理时延或耗电相等。
3. R 与 M 均参与训练，运动仍只有两类。新随机种子只支持同生成器留出检验。要支持外部泛化，需冻结后引入未知分叉位置、遮挡持续时间、成像过程或外部视频。
