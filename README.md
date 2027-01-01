# OccLoop

**[B45.19e · 提前补拍的代价](b45/timing/riskshift/README.md)**　相同九对图预算和固定放行名单下，跨运动风险表把旧选时方案的错认率从 0.6585% 降到 0.3065%。强化几何规则得到 0.2905%，没有观察到模型相对它的明确优势。保留了误伤、风险低估与最差工件组的反例。[论文段落](b45/timing/riskshift/manuscript.md) · [三文件复算](b45/timing/riskshift/reproduction.md)

[B45.19d · 双目都前后矛盾时，能否选对身份？](b45/timing/joint/README.md)　在 72 个新放行组的 294,912 次双目判断中，固定 A6 选时，冲突改判把期望错认从 2,290 次降至 1,629.05 次。对相同条件下的固定参数方法，学习优势未证实。换运动规律后，A6 虽将同图下界降低 25 次，配 Joint 却比旧选时多错 307.10 次。[失效分析](b45/timing/joint/diagnosis.md) · [三文件复算](b45/timing/joint/reproduction.md) · [下载双目案例](https://github.com/zhegu-sky/OccLoop/raw/main/b45/timing/joint/witness.html)

[B45.19c · 只换一次补拍时刻](b45/timing/trust/README.md)　同一批 108 个放行组、每次九对图加一次查询。用双目冲突风险选择第七对的时刻，固定规则 V 的首选错认从 1,743 次降到 1,395 次，纠正 364 次，新增 16 次。反向和同向错检等权时，网络接管单对证据反而多错 484 次。[下界与反例](b45/timing/trust/diagnosis.md) · [三文件复算](b45/timing/trust/reproduction.md) · [下载逐帧对照](https://github.com/zhegu-sky/OccLoop/raw/main/b45/timing/trust/witness.html)

[B45.19b · 一帧有时该忽略，有时决定身份](b45/timing/role/README.md)　新取 120 组双相机仿真，固定放行 108 组。主条件下，同一选时和名单上，错认率从旧网络的 13.275% 降至 2.464%，高分错认从 5,706 次降到 31 次。共同转速改变时，晚拍的 27,648 对中答案零翻转，但有 606 对持续错认。针对性无训练规则错认率为 2.041%，学习优势未证实。[失效分析](b45/timing/role/diagnosis.md) · [三文件复算](b45/timing/role/reproduction.md) · [下载逐帧对照](https://github.com/zhegu-sky/OccLoop/raw/main/b45/timing/role/pairs.html)

[B45.19a · 选对补拍时刻，为什么仍会认错工件](b45/timing/risk/README.md)　双目仿真新取 200 组，固定放行 180 组。主条件下，学习选时和简单方向规则动作相同。冻结网络错认率 14.442%，强化动态规划 26.265%，原稳健几何法 5.961%。13,310 次错认中，10,177 次早拍晚拍都错。158 组即使逐条预知哪个时刻能救回，仍追不上原几何法。减少高分错误的联合目标未通过。[配对诊断](b45/timing/risk/diagnosis.md) · [下载逐帧对照页](https://github.com/zhegu-sky/OccLoop/raw/main/b45/timing/risk/comparison.html) · [数据与复算](b45/timing/risk/reproduction.md)

[B45.18b-X · 看错的相机未知，如何选下一拍](b45/timing/exchange/README.md)　新取 400 组，用另一条可行轨迹的图模拟错检。错开时按方向分歧选时，J 的错认率从 14.716% 降到 8.333%，H 和稳健模板 E 也达到此界。两台同时看反时下界为 25%。按两台独立均匀错检合并，新选时相对 Phase 少错 3,184 次，高分误判却多 4,087 次。[同图反例](b45/timing/exchange/proof.md) · [错过了哪一拍](b45/timing/exchange/losses.md) · [风险代价](b45/timing/exchange/ranking.md) · [数据与复算](b45/timing/exchange/reproduction.md)

[B45.18b · 两台相机错开时刻错检](b45/timing/dual/README.md)　在 400 个新组中，错检错开让固定故障时刻的相反世界不再同图，原网络的拟态错认率却从 6.25% 升到 16.40%。同样重训的两套网络在此条件都零错认。在随机错开时，三项双目方向差把重训网络错认率从 3.18% 降到 0.84%，仍高于稳健几何模板的 0.11%。[逐帧演示](b45/timing/dual/receiver.md) · [错误分解](b45/timing/dual/mechanism.md) · [下载观测对照页](https://github.com/zhegu-sky/OccLoop/raw/main/b45/timing/dual/evidence.html) · [数据复算](b45/timing/dual/reproduction.md)

[B45.18a · 两件工件在入口都停转时，选时还能帮忙吗？](b45/timing/pause/README.md)　400 个新组，在两种运动分支的入口图完全相同、错检又模仿自然运动时，五个时刻中逐次选择三个也无法将同图异身份率降到 12.5% 以下。原入口线索消失后，模型错认从 2.78% 升到 6.25%，恰好达到这批配对的错误下界。随机错检下仍有改进空间。[下界与穷举](b45/timing/pause/limit.md) · [交换选时和读出](b45/timing/pause/changes.md) · [仿真数据与复算](b45/timing/pause/reproduction.md)

[B45.18 · 变速时何时该等到晚拍](b45/timing/repair/README.md)　另取 400 个新组，固定放行 360 组。第六对图给出不稳定的选时建议时，保留入口记忆的拍摄计划。新变速下，随机和拟态错检的错认率分别从 5.88% 降到 2.77%、从 5.45% 降到 2.96%。沿用原轨迹时，随机错检反而升高。一条简单规则给出了逐项相同的身份答案。[入口图的重要性](b45/timing/repair/entry.md) · [救回与损失](b45/timing/repair/changes.md) · [逐帧样例与复算](b45/timing/repair/replay.md)

[B45.18 · 遮挡后该在哪一刻再拍](b45/timing/README.md)　模型拿到第六对双目图，决定在 0.75 秒还是 1.25 秒补拍。960 个新组中预先放行 864 组，随机和拟态错检下，相反身份得到完全相同观测的比例从固定时刻最低 12.50% 降到 1.28% 和 6.22%。新系统的错认率低于强化动态规划和忽略上报的混合策略。[变速复验](b45/timing/stress.md)中，晚分叉关键机会有 93.68% 被选时器错过，系统优势主要来自身份读出。[逐帧示例](b45/timing/online.md) · [原图与复算](b45/timing/reproduction.md) · [下载六组交互样例](https://github.com/zhegu-sky/OccLoop/raw/main/b45/timing/view.html)

[B45.17a · 快门状态能减少错认吗](b45/execution/README.md)　800 个新组，固定放行 720 组。设状态上报有 5% 概率出错。快门每段反序一次时，学习解码器读取状态后，常规成像错认率从 13.71% 降到 10.58%，退化成像从 23.08% 降到 20.84%。快门正常时反而多错，未证整体优于强化动态规划。[云端复算](b45/execution/reproduction.md) · [下载离线交互图](https://github.com/zhegu-sky/OccLoop/raw/main/b45/execution/view.html) · [全部比较](b45/execution/contrasts.csv) · [仿真数据](b45/execution/bank)

[B45.17 · 四帧白光历史能帮助遮挡后恢复身份吗](b45/reference/README.md)　960 个新组，固定放行 864 组。稳定色差、常规成像时，强化动态规划配合历史校正，错认率从 14.51% 降到 7.77%。同图 Fisher 为 7.68%。退化时收益未通过检验，单镜头反向时历史可能有害。[云端复核](b45/reference/reproduction.md) · [逐帧程序与测速](b45/reference/online.md) · [下载离线对照页](https://github.com/zhegu-sky/OccLoop/raw/main/b45/reference/view.html) · [原图](b45/reference/bank)

[B45.16b · 相机触发有偏差时，遮挡多久会混淆身份](b45/duration/README.md)　固定放行 864 组。六次内部拍摄重新排时后，±8 ms 范围内的 27,648 份放行输入都唯一恢复。强化传统动态规划也全部答对。低估时钟偏差 2 ms 时，构造的整帧故障让一半判断只保留了错误身份。 [离线对照](https://github.com/zhegu-sky/OccLoop/raw/main/b45/duration/view.html) · [如何复算](b45/duration/reproduction.md) · [完整比较](b45/duration/contrasts.csv)

[B45.16a · 触发时刻偏差](b45/trigger/README.md)　允许每次曝光的实际时刻有偏差。两秒内六次内部观测，原排程允许的偏差须小于 1.5 ms，重新排时可以放宽到小于 9 ms。给出边界、反例和无须精确时钟的身份恢复程序。限定在有界角度与故障模型。[下载交互计算器](https://github.com/zhegu-sky/OccLoop/raw/main/b45/trigger/limits.html)

[B45.16 · 遮挡持续一段时间时，六次补拍怎样安排](b45/bursts/README.md)　在九对图预算下，两个构造反例的强化动态规划各从 864/1,728 错认降至 0。随机运动下未显著胜过均匀拍摄。同图投票也全部答对。20 个放行组的角度误差超界，未通过风险门槛。[离线对照页](https://github.com/zhegu-sky/OccLoop/raw/main/b45/bursts/view.html) · [测量与结论](b45/bursts/coverage.csv) · [超界明细](b45/bursts/breaches.csv)

[B45.15m · 彩色照明与假转动](b45/spectrum/README.md)　同样大小的镜头色差，方向决定补拍是否有效。常规成像下，径向条件错认从 993 降至 497 次，切向条件从 997 变为 1,013 次。每项 6,912 次。未证同图学习优势。[离线对照页](https://github.com/zhegu-sky/OccLoop/raw/main/b45/spectrum/view.html) · [推断程序](b45/spectrum/inference.md) · [原始读数](b45/spectrum/bank)

[B45.15l · 在同一幅图中判断运动方向](b45/mosaic/README.md) · 880 个新组，相同九对图预算、792 组放行名单和强化动态规划。交错曝光选时把常规错认率从 13.57% 降到 3.84%，退化从 20.85% 降到 14.66%。同图 Fisher 达到 3.66% 和 14.73%。未确认逻辑回归的额外收益。需要像素级时间控制。[单条推断](b45/mosaic/inference.md) · [下载交互图](https://github.com/zhegu-sky/OccLoop/raw/main/b45/mosaic/view.html) · [64 项比较](b45/mosaic/contrasts.csv) · [物理筛选](b45/mosaic/coverage.csv) · [复算](b45/mosaic/reproduction.md)

[B45.15k · 相机偏转何时让旧记忆产生误导](b45/registration/README.md) · 800 个新组。相机持续偏转时，常规成像下比原 Fisher 少错 268 次。复位后多错 255 次，四种工况等权后总计多错 1 次。没有通过全面优效检验。[相机原图与错误分解](https://github.com/zhegu-sky/OccLoop/raw/main/b45/registration/view.html) · [88 项比较](b45/registration/contrasts.csv) · [单角差的局限](b45/registration/scalar.md) · [复算](b45/registration/reproduction.md)

[B45.15j · 单条历史选时与配对偏移](b45/centering/README.md) · 720 个新评估组，同预算同名单。中点约束让成对模型的常规错认率从 12.54% 降到 8.37%，退化成像从 21.76% 降到 19.41%。同输入 Fisher 分别为 8.18% 和 19.02%。两种非对称曝光策略在选时上都超过 43 个另行拟合的均匀曝光对照。[单次调用](b45/centering/sampler.py) · [模拟输入](b45/centering/prefix.npz) · [证据](b45/centering/contrasts.csv) · [复算](b45/centering/reproduction.md)

[B45.15i · 成对排序与单次选时](b45/onset/README.md) · 320 个独立开发组，720 个全新评估组。位置匹配后，成对模型 648 组排序全对，只有 239 组两次都选中。配共同强化动态规划错认 15.78%，传统 Fisher 为 9.84%。开发后登记的历史方向校正为 7.91%，退化成像下和 Fisher 仅差一次错认。[交互图](https://github.com/zhegu-sky/OccLoop/raw/main/b45/onset/plot.html) · [50 项比较](b45/onset/contrasts.csv) · [方法](b45/onset/method.md) · [复算](b45/onset/reproduction.md)

[B45.15h · 快门准确仍同图，改变补拍时刻](b45/sampling/README.md) · 640 个新组，固定九对图。入口有提示时，原模型由固定前移的 25.00% 降至学习选时的 12.85%。同选时加一次转向约束的残差动态规划为 12.46%。消去提示后原模型为 25.04%，接近三张时间表下的 25% 下界。[同图证明](b45/sampling/proof.md) · [相机演示](https://github.com/zhegu-sky/OccLoop/raw/main/b45/sampling/viewer.html) · [数据](b45/sampling/errors.csv) · [复算](b45/sampling/reproduction.md)

[B45.15g · 转向次数如何改变证据](b45/turncount/README.md) · 转向时刻未知且只允许反向一次，极端反向并有一次曝光反序时把模型错认率从 26.81% 降至 22.32%。两次转向却使模型从 0.87% 升至 9.51%，53 个放行组被误导。允许两次转向后该工况回到 0.83%，同时放弃部分原有纠错。相同增强的局部方向动态规划仍在主迁移条件领先。[条件推导](b45/turncount/proof.md) · [数据](b45/turncount/errors.csv) · [分歧](b45/turncount/reversals.csv) · [复算](b45/turncount/reproduction.md)

[B45.15f · 匀转能恢复身份，也会误导](b45/speed/README.md) · 极端反向且单次曝光反序时，学习模型与强化动态规划加入相同角度规则后都降至本批零错，只用入口和后续位置也能做到。换到变速、平滑与短时转向，有 39 个放行组收到错误建议。两类主迁移工况的模型为 4.24%，相同增强的局部方向动态规划为 4.20%，保留原策略。[反例](b45/speed/counterexamples.csv) · [交互复核](https://github.com/zhegu-sky/OccLoop/raw/main/b45/speed/cases.html) · [数据](b45/speed/errors.csv) · [复算说明](b45/speed/reproduction.md)

[B45.15e · 同一位快门记录究竟值多少](b45/value/README.md) · 在 1,152 个新放行组上，允许同一模型按回复改变身份，期望错认率从 20.05% 降至 12.28%。局部方向优先的动态规划仍以 11.33% 领先。极端反向且时序正常时，上一轮模型即使收到准确记录也会因放宽另外三个时刻的方向多错 28 次，保留原策略。[机制与公式](b45/value/method.md) · [结果表](b45/value/errors.csv) · [离线交互页](https://github.com/zhegu-sky/OccLoop/raw/main/b45/value/viewer.html) · [复算说明](b45/value/reproduction.md)

[B45.15d · 快门记录会纠错还是误伤](b45/gain/README.md) · 在未参与本轮拟合的两类双目仿真中，预测能否改判更准，但错认率为 13.99%，去掉回复分支特征为 12.98%，简单规则为 12.51%。极端反向时，即使快门记录准确，放宽其余时刻的方向仍把 21 次采信中的 20 次从对改错。保留原动态规划。[误伤与同图下界](b45/gain/mechanism.md) · [640 行数据](b45/gain/errors.csv) · [离线交互页](https://github.com/zhegu-sky/OccLoop/raw/main/b45/gain/diagnostic.html) · [复算说明](b45/gain/reproduction.md)

[B45.15c · 读对局部方向能否恢复身份](b45/local/README.md) · 共用一次快门查询、假设误码率 5%，变速反向时从原峰值法的 2.43% 降至 0.65%，仅校正残差则为 0.13%。镜像双反序时提案错 10.14%，允许其他时刻各自反序的强化动态规划错 7.10%。保留原方法。[数据表](b45/local/errors.csv) · [离线交互复算](https://github.com/zhegu-sky/OccLoop/raw/main/b45/local/sensitivity.html) · [复核说明](b45/local/reproduction.md)

[B45.15b · 只核对一次曝光执行记录](b45/readback/README.md) · 在画面相同、身份相反的双反序仿真中，额外查询一位模拟记录，假设误码率 5%，期望错认率由 50% 降至 7.94%。简单峰值法为 7.58%，两类保护工况出现退化，保留原动态规划。[原始数据](b45/readback/bank) · [只读复算](b45/readback/reproduction.md) · [失误分解](b45/readback/trace.json)

[B45.15a · 双相机曝光顺序故障](b45/polarity/README.md) · 单次反序时推测故障位置，9,216 次判定由 677 错降至 627 错，未通过预定检验。极端反向且时序正常时反而多错 159 次。两次反序可产生完全相同的图像和相反身份。[成对反例与证明](b45/polarity/proof.md) · [交互演示](https://github.com/zhegu-sky/OccLoop/raw/main/b45/polarity/witness.html) · [原始数据](b45/polarity/bank)

[B45.14 · 曝光时间方向与遮挡身份恢复](b45/arrow/README.md) · 2,304 次镜像判定中，固定强化动态规划，只学习转向测量，错误从 111 次降至 20 次。再学习路径排序错 40 次。渐变曝光未胜过平均采光时刻相同的错时矩形曝光。[逐帧演示](https://github.com/zhegu-sky/OccLoop/raw/main/b45/arrow/evidence.html) · [双相机数据](b45/arrow/bank) · [CPU 复核包](https://github.com/zhegu-sky/OccLoop/raw/main/b45/arrow/OccLoop-B45.14-CPU.zip) · [查新](b45/arrow/prior.md)

[B45.13 · 不可互穿、运动方向和转向限制](b45/turns/README.md) · 正常工况唯一判定率由 78.43% 升至 85.79%。学习型评分器错 3 次，强化动态规划错 9 次，未通过主检验。[急反向追加验证](b45/turns/guard/README.md)中，允许一次反向的动态规划把错误从 187 次降至 31 次，极端边界却多错 40 次。[相同画面、相反身份的反例](b45/turns/twins.md) · [双相机数据](b45/turns/guard/bank) · [免训练检查接口](b4513_predict.py)

[B45.12 · 带定位误差的遮挡恢复](b45/lenses/README.md) · 1,728 次主判定中，联合检查比逐对检查多确定 9 次身份，三帧检查也能解决这 9 次。与删帧二阶动态规划搭配后仍错 188 次。把入口前四帧纳入位置约束后，全部 643 次歧义仍有两种可行身份。[判据与反例](b45/lenses/proof.md) · [双相机数据](b45/lenses/bank) · [逐条复算](b45/lenses/audit.md)

[B45.11 · 遮挡前能判断后续运动是否满足恢复条件吗](b45/forecast/README.md) · 十段未用于开发的双目标外部记录，九段排序改善。轻量预测器与几何对照的平均 AUROC 分别为 0.9345 和 0.9276。提前标记未达到可靠性目标，删帧二阶动态规划的身份恢复优于三路投票。[冻结方案](b45/forecast/plan.md) · [完整结果](b45/forecast/results.json) · [整数复核](b45/forecast/precision.json)

[B45.10 · 遮挡后何时能确定工件身份](b45/paper.md) · 给定连续间距、速度和定位误差界，推导保证身份恢复所需的最少拍摄次数。一个三工件仿真例子中补拍从五次减至三次，删帧动态规划同样全对。时钟失准导致 60 次错答，提前给出一位模拟时钟信号并重新选时后恢复。[证明](b45/noise/proof.md) · [时钟与错误分析](b45/clock/README.md) · [下载 CPU 复核包](https://github.com/zhegu-sky/OccLoop/raw/main/b45/OccLoop-B45-CPU.zip)

[B45 · 遮挡中两次取图何时足够](b45/README.md) · 特定交换工况下，入口选时配合几何解码使 1,728 次判定从 571 错降至 0，网络和简单公式持平。触发独立时网络错 696 次。公开真实轨迹上，预测接近时刻比等间隔取图多错 7 个窗口。[判据](b45/identifiability.md) · [双相机案例](https://github.com/zhegu-sky/OccLoop/raw/main/b45/explore.html) · [复算与数据](b45/reproduction.md)

[截至 B44 的项目成果概览](b44/overview.md) · [B44 多运动假设与自主改判](b44/README.md) · 强化动态规划进入 17 路候选。旧规律复测净救回 58 次，全新规律净多错 1,043 次。[对照报告](b44/axis/report.md) · [双相机案例](https://github.com/zhegu-sky/OccLoop/raw/main/b44/axis/explore.html) · [CPU 示例](https://github.com/zhegu-sky/OccLoop/raw/main/b44/OccLoop-B44-edge.zip)

[B43 持续误判与多候选风险判断](b43/README.md) · 运动偏移干预、独立复验和未见运动族失效。

[B42 运动变化、粘连分离与身份关联](b42/README.md) · 换时负结果、跨生成器复验与噪声复核。

[B41 跨环境调度与回退](b41/README.md) · 像素退化、混合流和统一成像复核。

[B40 重复采样与收益校准](b40/README.md) · 相同放行名单、收益复现性与独立验证。

[B39 证据价值与双相机调度](b39/README.md) · 等预算取图、共同放行名单与误伤评估。

[B38 延迟证据与记忆隔离](b38/README.md) · 身份纠错、缓存缺帧和出区同像反例。

[B37 无标签环境变化检测](b37/README.md) · 稳定工况、渐进漂移与快速切换。

[B36 运动可信度与工况切换](b36/README.md) · 双分支判断、跨作业记忆与切换代价。

[B35 速度线索与跨环境泛化](b35/README.md) · 三联干预、残差评分与常规环境回归。

[B34 连续漏帧与逐段放行](b34/README.md) · 专家门控、迁移失败与配对诊断。

[B33 漏帧下的跨遮挡身份恢复](b33/README.md) · 六假设记忆、动态规划与独立融合验证。

[B32 物理可达性与稀疏观测](b32/README.md) · 遮挡区抽样、漏帧与多假设放行。

[B31 跨遮挡身份保持](b31/README.md) · 连续运动、六种身份假设与延迟放行。

[B30 观测可辨识性](b30/README.md) · 相机、光照、时序、图像与身份置换诊断。

[B29 个体换光效应与名单解耦](b29/README.md) · 固定名单、动态放行与独立校准复验。

[B28 反事实净救回](b28/README.md) · 双向错误转移、干预误伤与放行名单归因。

[B27 可纠错性和有限换光](b27/README.md) · 等配额下的纠错机会利用与误伤。

[B26 持续错误与反事实换光](b26/README.md) · 预测、换光和身份记忆修正。

[B25 风险敏感选光](b25/README.md) · 重复观测收益分布与可学习的判断保留。

[B24 反事实光向排序](b24/README.md) · 同场景排序、重复噪声与记忆保护实验。

[B23 反事实补拍收益预测](b23/README.md) · 纠错、误改与同组光向选择。

[B22 动态补拍与风险判断](b22/README.md) · 固定平均预算对照、在线配额与自主拒绝。

[B21 主动补光与身份可辨识性](b21/README.md) · 相同双相机预算、50% 在线配额及强反光复验。

[B20 同色工件与反光分离](b20/README.md) · 双光照表面记忆、跨纹理方向复验与不可辨识对照。

[B19 循环倾角校准与视觉记忆](b19/README.md) · 相机漂移、光泽与曝光变化的冻结复验及同场景干预。

[B18 双视角一致性与遮挡恢复](b18/README.md) · 三维干扰、视角外推、标定误差与同场景背景干预。

[B17 双相机开放集合视觉记忆](b17/README.md) · 形状、尺寸、数量变化与假目标压力测试，含逐组失败记录和强化规则对照。

[B16 自主定位与跨域视觉记忆](b16/README.md) · 新材质与相机视角冻结测试，含假目标和纹理错位复核。

[B15 双相机选择性视觉记忆](b15/README.md) · 直接从 RGB 学习局部写入，包含入口干预与高相似度复验。

[B14 可训练的反事实记忆决策](b14/README.md) · 保留动作有初步收益，清空记忆未显示稳定优势。

[B13 经验可信度与自主遗忘](b13/README.md) · 换道规律改变后，复杂遗忘尚未稳定超过固定衰减。

[B12 闭环反馈与车道先验](b12/README.md) · 分开验证补看、记忆与放行，含独立压力复验。

[B11 暂时偏色与持久变化](b11/README.md) · 配对双相机测试，区分状态预测、在线辨别与身份错配。

[B10 双时间尺度记忆与自主回滚](b10/README.md) · 检出污染并不保证减少错配，含双路共同偏色反例。

[B09 双相机自监督循环适应](b09/README.md) · 连续漂移下更新有益，突变时传统滤波组合更稳。

[B08 双相机在线补看与风险估计](b08/README.md) · 未知噪声下学习选点失效，相机排序约束追回损失。

[B07 一次局部补看与等放行率实验](b07/README.md) · 主动选点优于固定中间，学习策略未超过强化规则。

[B06 三工件无标记身份恢复](b06/README.md) · 优于纯几何，尚未证实优于强化色差规则。含 12,894 张图像。

[B05 双相机身份复核与延迟定位](b05/README.md) · 同预算几何策略仍是强基线。含 9,152 张 MuJoCo 图像、训练代码及逐段查询记录。

[遮挡恢复与身份替换实验 B03 / B04](recovery/README.md) · 新增 12,960 帧。位置恢复与同条件规则持平，外观和轨迹完全相同的替换无法凭现有输入辨认。

[OccLoop-V2 · 两轮实验、训练权重与复现](v2/README.md) · 方形组优于指定几何规则，三轮相对单轮的稳定优势尚未证实。下文为首版历史结果。

[A01 有效性与原创性核查](audit/README.md) · 32 对新序列支持系统级改动，尚未证明神经评分优于同信息规则。输送带路径只执行一轮评分。

[新实验 · 挡板边缘补全与在线校准，含 1,920 张压力测试图像](data/calibration/README.md)

**输送带实验**　[下载两套 RGB 仿真数据、查看双参考方法与离线复查示例](data/README.md) · [跟踪脚本](belt.py) · [逐条件统计](data/belt-summary.json)

**When should a tiny tracker refuse to update its memory?**
一个可在 CPU 上从零训练的具身视觉研究原型。给第一帧中的目标点，跟踪器逐帧选择一个候选，或在证据不足时保留上一次可信状态。640 个可训练参数只计算候选评分网络，不包括 RGB 连通域提取和手写运动逻辑。

![同色物体穿过被遮挡目标附近，白框表示当前更新，HOLD 表示暂停](results/preview.gif)

上图来自种子 100 的三轮完整模型 full。它是合成 RGB 视频，展示跟踪决策，不代表实机表现。

## 快速运行

Python 3.12，CPU 即可。在新建的虚拟环境中执行，输出目录必须不存在。

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python demo.py runs/replay
python analyze.py runs/replay/frames.csv
```

demo 从头训练并输出权重、逐帧记录、指标和 GIF。已附 [权重](results/weights.npz)、[逐帧 CSV](results/frames.csv)、[汇总](results/metrics.json) 和 [配对区间](results/paired.txt)。本次使用 NumPy 2.5.5、Pillow 13.0.0。不同线性代数库可能产生数值差异。

已有按文件名补零排序的 PNG 序列时，传入目标在首帧的像素坐标。首帧选最近的彩色连通域。默认 motion_one，支持 motion、motion_nn 和 full。

```bash
python infer.py path/to/frames 166 87 --method motion_one
```

## 模型与假设

1. [RGB 前端](tracker.py) 以色差提取连通域。只适用于背景低饱和、前景色彩鲜明的简单场景。相接的物体可能被合并。
2. 每个候选编码六个量，分别为运动预测距离、首帧颜色差、面积变化、距最近更新的时间、空候选标记、回看两帧得到的速度差。回看只使用历史图像。在同色候选中按距离估算其前身，再和目标记忆中的速度比较。
3. [共享循环单元](cell.py) 对每个候选执行 h' = tanh(xW + hU + mean(h)C + b)。16 维隐状态每帧清零，迭代中共享权重。统一读出头在所有候选及空候选上做 softmax。跨帧保留目标位置、速度和初始外观。
4. **反事实记忆检查**。full 先选出赢家，再移除赢家重算。若其他物体仍获得合计超过 50% 的概率，拒绝写入。这个假设可以通过与 motion 比较直接证伪。只有一个干扰物而真目标完全消失时，这一检查尤其容易失效。
5. 用 700 批合成候选特征训练，每批 96 例，随机初始化固定，循环深度依次在 2、3、1 间切换，共享参数通过时间反向传播与 Adam 更新。训练标签由候选生成器给出。未使用评测视频训练，网络也没有直接学习原始像素。

## 配对实验

[场景生成器](scenes.py) 对每个种子生成有、无同色干扰的两段视频，保持目标轨迹与遮挡时段一致。隐藏期不画目标，用灰色遮挡区域代替。只用首帧目标点初始化。每段其余 35 帧均计分。开发使用种子 0–7，报告使用 100–131，共 32 对。开发中调整过场景和模型，以下属于探索结果。

|同色干扰组|可见帧正确 ↑ / 950|可见帧错位 ↓|遮挡时误更新 ↓ / 170|
|---|---:|---:|---:|
|最近邻 nearest|383|550|156|
|带运动证据的最近邻 motion_nn|905|0|5|
|无回看单轮 one|383|567|167|
|无回看三轮 shared|383|550|157|
|无回看三轮加检查 gate|367|516|157|
|带回看单轮 motion_one|912|0|10|
|带回看三轮 motion|892|18|10|
|三轮加检查 full|892|18|10|

可见且中心距离不超过 3 像素算正确，未输出也计入分母。遮挡时任何输出均为误更新。无干扰对照中 motion_one 为 950/950，遮挡误更新为 0/170。评测只检验位置，无法分辨同位置的不同身份。

**目前最有用的是运动证据。** 完整模型的移除检查执行了 920 次，未拦截任何写入。更多循环也没有显示出稳定优势。默认单轮模型比运动最近邻多定位对 7 帧，也多误更新 5 帧。按视频等权、配对重采样 10,000 次，可见正确率差为 +0.74 个百分点，95% 百分位区间为 [+0.11, +1.49]。遮挡误更新率差为 +3.08 个百分点，区间为 [+0.78, +5.87]。这仅描述当前合成分布，未覆盖训练随机性。

## 研究边界

当前只做单目标身份关联与拒绝更新。没有开放词汇识别、机器人闭环控制或端侧硬件测速。下一步在未见的运动反转、背景和遮挡规则上冻结阈值复测，记录遮挡后 3 帧内恢复率和端到端时延。

[TapNext++](https://arxiv.org/abs/2604.10582) 研究在线点跟踪，[DAM4SAM](https://github.com/jovanavidenovic/DAM4SAM) 研究干扰物感知记忆。OccLoop 的实验聚焦在小型候选网络中分别干预运动证据、循环深度和记忆写入。没有复用上述权重，没有做跨基准性能比较，也不主张学术首创。

MIT License
