# 从封存的双目数据复算选时修正

[结果与失败条件](README.md) · [采样前方案](plan.md) · [逐帧选时器](../stable.py) · [复核程序](../../../b4518i_check.py) · [核对记录](review.json)

## 先看逐帧决定

这两份示例只含相机给出的灰度、标定、曝光指令与时间，不含模拟真值。按[主试验逐帧说明](../online.md)保留相对目录，再加入 [stable.py](../stable.py) 及下面两份样例。在第六对图到达时，程序输出新的触发时间和是否回退。后续图必须符合当时选定的时间线。示例参数给状态查询返回 0，可改为 1 检查两个条件回答。

```sh
python -B b45/timing/stable.py b45/timing/repair/example_override.npz --bit 0
python -B b45/timing/stable.py b45/timing/repair/example_return.npz --bit 0
```

- [改用早拍](example_override.npz)取首个没有回退且覆盖入口记忆的样本。第七对在 0.75 秒。测得偏差约 0.954 弧度，C 的分数范围为 [−5.684, −5.191]，在整个范围都选早。
- [恢复晚拍](example_return.npz)取首个回退并改变 C 的样本。第七对在 1.25 秒。测得偏差约 0.078 弧度，分数范围为 [−2.973, 2.475]，跨过零。原 C 选早，回退到入口记忆后改为晚拍。

预先固定每个新组抽一个样本的规则。[400 次逐帧复算](online.json)中，250 次早拍、150 次晚拍。190 次触发回退，其中 74 次改变了 C 原计划。另有 55 次没有回退且改变入口记忆的决定。所选时刻、候选、查询地址和 G、H 对两种上报的 1,600 个条件回答与批量预测一致。它们覆盖全部 400 组，并非按放行正确率挑选。

## 取得与复算证据

- [先发布模型、假设和对照 14e6d01](https://github.com/zhegu-sky/OccLoop/commit/14e6d01dfb582dd5656098bd962d7c48c4e4ca71)，随后[封存原图和回答 fc0dede](https://github.com/zhegu-sky/OccLoop/commit/fc0dede9771b5b2166f00fa8641a7a0b7de16ada)，再[公开评分和复算结果 7c319fb](https://github.com/zhegu-sky/OccLoop/commit/7c319fbc0178e765282cdab62349953c360b6f86)。封存摘要见 [bound.json](bound.json)。这是同一项目中的独立实现核对，采样和审计仍复用一部分前置程序。
- 在[主复算说明](../reproduction.md)的检出步骤中，将 git fetch 的最后一个参数替换为 `7c319fbc0178e765282cdab62349953c360b6f86`，取得源码并按该页准备依赖。在这个检出目录执行 `python -B b4518_checkout.py ../occloop-b4518-repair`，再 `cd ../occloop-b4518-repair`，只在新目录中复算。这样可以严格还原 11 个前置程序末行的原始字节。以下命令按 Linux 书写。最后一条是完整的图像与规则复核，可以先用 `--law D --stop 1` 检查一份分片。

```sh
lock=c89e1f929ea8dfda40455723fae21cc53d3f874091eb23b32bde1da608685fae
python -B -m unittest -v test_b4518i
python -B b4518i_design.py verify
python -B b4518i_score.py --lock "$lock"
python -B b4518i_check.py --tables-only --lock "$lock"
python -B b4518i_stream.py --lock "$lock"
python -B b4518i_overlap.py
python -B b4518i_pairs.py
python -B b4518i_check.py --lock "$lock"
```

需从零生成时另取本轮[采样前的代码版本](https://github.com/zhegu-sky/OccLoop/tree/14e6d01dfb582dd5656098bd962d7c48c4e4ca71/b45/timing)。也用 b4518_checkout.py 将这个版本复制到另一个新目录，保留前两次试验的封存记录，确认 repair 目录中只有 plan.md。依次运行 `python -B b4518i_design.py make`，以输出的摘要运行评分程序和完整复核程序。逐帧样例第一次生成时给 b4518i_stream.py 加上 `--write`。重新渲染得到的新分片不覆盖已封存数据。两份额外的描述性核对程序 [overlap](../../../b4518i_overlap.py) 和 [pairs](../../../b4518i_pairs.py) 随评分一并发布，读取三次公开实验的表格和预测。只在核验原始封存版本时使用。不加参数即重算并比对结果，首次生成这两张表才使用 --write。

### 数据字段

每对 N/Q 使用相同工作组、相机配置、曝光、噪声和放行标记。[设计](design.npz)中的 profile 两列分别是有符号的峰值角位移和局部时间中心。raw 的压缩方法与[主试验](../method.md)相同。out 的前五个轴为分片内组、相机状态、执行、八种替代情况和世界。choice 六列为 014、034、C、Phase、Memory、Rule。extra 两列为 U、V，0 选早拍，1 选晚拍。limits 保存区间上下界，fallback 标记 U 是否使用入口记忆。policies 按 014、034 两条时间线，G/B/P/K/H/T 六个读出及上报 0 和 1 分列。

[组表](groups.npz)按 R/M、N/Q、组、选时、读出的顺序存错认。loss 的单位是 1/20 次错认。分散在各运动成像记录中的同一组，在推断时只计一次。correct 和 flipped 是状态准确或误报时的错误数。overrides 记录相对入口记忆改变触发时刻的次数，fallback 只对 U 有定义。

## 核验的粒度

本机已有 CPU 环境完成了 490 项 B45 回归测试。另外从 GitHub 获取 [7c319fb](https://github.com/zhegu-sky/OccLoop/commit/7c319fbc0178e765282cdab62349953c360b6f86)，使用仅含公开文件的独立目录。检出程序校验了 49 个前置文件，按封存摘要还原 11 个末行回车。在不允许改写已发表数据的条件下，运行本轮相关的 35 项测试、封存核验、完整重新评分、统计复算、400 例逐帧核对、两份描述性核对和两个示例，还从 D 的第一份分片重建了原轨迹与新变速的图像及决策。十条命令均通过。公开副本没有重训模型或重生成整套样本。

[逐像素与条件回答复核](review.json)在本机原始工作目录进行。[复核实现](../../../b4518i_check.py)独立重建共同段角运动、投影、每次曝光的九个积分点、模糊与传感器扰动，核查区间极值、选择、物理路径以及条件回答。统计采用另一种精确二项式递推和不同批次大小重建 68 组比较，核对逐组差值和 20,000 次整组重采样的摘要。独立实现仍共用部分前置的光学、参考路径和读出组件。不能替代外部团队独立验证。

## 补充表格

- [工况明细](strata.csv)按干扰、运动变化、成像、分片、选时记录。20 后缀的量以 1/20 次错认为单位。
- [关键拍摄机会](pivotal.csv)按分叉和时刻统计错选。corrected、spoiled 分别是 U 相对 C 新增的正确、错误选时。
- [改答与误伤](overlap.csv)比较 U 与各参考策略的逐次选时，分开统计两世界同图状态的变化和 H 预测的改变。分母 n 为单次判断数，pivotal_twins 两列按世界对计。
- [跨分叉证据](paired_inputs.csv)把需要早拍和需要晚拍的机会逐项匹配。same5、same6、same_all 是入口、第六对和前六对图字节相同的机会数。A 表示主试验，N、S、Q 分别代表补充试验的原运动、正弦平方和四次多项式变速。两份诊断表均不新增显著性检验。
