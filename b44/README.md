# B44 多运动假设与自主改判

**强动态规划值得作为候选。已知规律的纠错能力尚未迁移到全新规律。** 在最后的独立补充试验中，4,419 参数的比较器用 17 路策略给出的建议决定是否推翻动态规划。已见规律的新样本净救回 58 次，四种全新运动却净多错 1,043 次。未知运动下不能据此让网络自动接管身份放行。

[项目成果概览](overview.md) · [补充实验完整报告](axis/report.md) · [数据与复现](axis/README.md) · [离线对照与双相机案例](https://github.com/2471946656-crypto/OccLoop/raw/main/b44/axis/explore.html) · [下载 CPU 示例](https://github.com/2471946656-crypto/OccLoop/raw/main/b44/OccLoop-B44-edge.zip) · [原创性与先例](axis/related.md) · [三类监督与直接回归对照](axis/contrast/README.md)

每组有三件同形无标记工件，已知标定和时序。仿真沿用 V003 双相机投影，常规入口与出口各五对图像，遮挡内固定 3/8、5/8 两次观察。每条流独立预抽 72/80 工件组放行。所有方法和四版成像都使用同一份名单。每个判定只用一版第二次成像。任何一件身份错或测量缺失，整组计错。比较严格匹配成像和名单，未对齐计算资源。仅在独立可辨识性反例中额外研究了改变取图时刻。

## 各轮主试验

每行是该轮新生成、未用于该轮训练选择的四种运动。前轮运动可在下一轮进入开发集。各行难度和对照不同，只在同一行比较方法。对照列给出该轮有代表性的已测方法，不按各轮分数做纵向提升排名。

|阶段|主问题|判定数|模型错|同批对照及错数|可支持的结论|
|---|---|---:|---:|---|---|
|[B44.1](round1.md)|动态规划能否补充原有八项建议|23,040|4,637|B43.2 为 5,748，拟合 DP 为 6,371|首轮总体达标，四族中只有分段停顿单独通过|
|[B44.2](joint/report.md)|全路径重组能否突破首选限制|27,648|8,032|手工最优分配模板 343|学习残差会推翻有效的物理判断|
|[B44.3](check/report.md)|物理初判加限幅改判|27,648|1,585|解析积分规则 1,309|修复前轮大量错误，仍落后于强物理规则|
|[B44.4](mixture/report.md)|按当前测量组合 16 种解释|27,648|2,087|物理组合 832|学习器低估了整体滑移|
|[B44.5](history/report.md)|无标签历史能否校准策略可信度|36,864|1,353|各向异性 DP 866，物理组合 1,188|删除两种 DP 重训会多错，历史贡献未通过检验|
|[B44-DP 补充](axis/report.md)|强 DP 作初判，逐个比较救回和误伤|27,648|4,135|初判 3,092，纵向权重 10 的 DP 3,085|超过前代和普通 DP，未超过强 DP|

- [相同像素、不同真实身份](check/twins/README.md)给出四个真实历史共用同一套图像的具体反例。等权时用该观测最多判对 25%。保持观察次数并改取图时刻，普通 DP 在该构造的 1,152 个判定上从 864 错降至 7 错。没有证明模型能自主发现这些时刻。
- [同样的工单，只换顺序](history/report.md)分离了当前测量与过去经验。另见[让行耦合干预](check/intervention/README.md)和[开合、分流与历史分离](axis/intervention/README.md)。干预修改了轨迹，结论只用于定位失效来源。
- [最新覆盖审计](axis/audit.json)显示 4,135 次错误中有 3,354 次本来就有策略给出了正确建议。最值得检验的后续问题是能否识别当前工件组与历史分布的失配，从而避免覆盖正确初判。现有置信度在分流合流中会过度乐观。
- [定位误差诊断](axis/position/README.md)保留同一轨迹和采样时刻，用精确匿名位置替换测量。原先四版全错的 975 组有 959 组仍错。全新规律每组只计一次，共 6,912 次。首版总错仍为 1,036，其中 44 组由错转对，另 44 组由对转错。
- [时间反向复核](axis/reverse/README.md)重新解释相同测量，在原新四族少错 211 次。1,805 次原误伤中有 1,533 次正反一致。若只允许在分歧时退回初判，即使完美选择，在这批工单上仍至少比强 DP 多错 771 次。该结论只针对这个有限的动作集合。
- [独立归档核对](archive.json)汇总六轮 980 个源分片的名单、真值、测量有效性和主要方法的实测计数。从根目录运行 `python b44/verify_archive.py`，只依赖 NumPy 和标准库，不导入训练器。验证同一提交中的 [NPZ、PT、ZIP 校验值](SHA256SUMS)及各轮逐工件统计。自行重训或重存数组后可加 `--counts-only` 区分计数一致与文件字节一致。不要在核对前运行会更新参考文件的 `--record`。

## 运行环境和快速核查

- **看数据**时可直接下载[离线对照页](https://github.com/2471946656-crypto/OccLoop/raw/main/b44/axis/explore.html)，无需 Python。内置的 6 个案例可以按采样时刻检查双相机原图、初判、网络判定和真值。
- **复核主要结论**时可直接下载[记录与复核脚本](https://github.com/2471946656-crypto/OccLoop/raw/main/b44/OccLoop-B44-evidence.zip)。解压后运行 `python recheck.py`，只依赖 NumPy。包含完整逐次决策、锁定名单与[精确配对检验](axis/recheck.md)，不需要下载所有图像。
- **单独推理**时可解压 [OccLoop-B44-edge.zip](OccLoop-B44-edge.zip)，按[轻量版说明](edge/README.md)操作。已有中心坐标时只需 NumPy。原始图像路径需要 OpenCV。包内 `python paired_demo.py` 会从 139 个原始工件组依次推理，重建六个案例的上下文。真实工位的坐标单位、标定和检测可靠性需另外验证。
- **研究复现**需要从 OccLoop 仓库根目录运行，确保历史权重、投影和数据文件齐备。这里记录的[直接依赖](../requirements-b44.txt)为本机 Windows x64、Python 3.12.14 实测版本，PyTorch 为 2.7.1+cpu。不同平台的重新训练可能受浮点运算影响。MuJoCo 和 Pillow 由上游模块引入。本轮使用已存 V003 投影及平面成像器，复核无需连接真实相机或调用 EdgeOV 仓库。
- 在已有研究环境里，下面的命令不重训和不写入新的结果。最后一项只使用轻量依赖。大部分耗时来自重提取、重复计分和物理回放。训练与图像重建命令见各轮文档。

~~~sh
python b44/verify_archive.py
python -m unittest -q test_b44 test_b442 test_b443 test_b443_detour test_b443_twins test_b444 test_b445 test_b446 test_b446_intervention test_b446_explore test_b446_position test_b446_contrast
python b44/edge/test_edge.py
~~~

## 原始记录

[第五轮无标签历史与重排试验](history/report.md) · [数据与复现](history/README.md) · [相关研究和验证条件](history/related.md)

[第四轮运动假设组合与失败复核](mixture/report.md) · [轻量版说明](edge/README.md) · [下载独立示例](OccLoop-B44-edge.zip)

[第三轮物理核查与限幅改判](check/report.md) · [同像素四种历史与取图时刻干预](check/twins/README.md) · [复现](check/README.md)

[第二轮跨运动失败及原因](joint/report.md) · [路径方法与复现](joint/README.md) · [新名单和测试统计](joint/results.json)

[首轮结论、机制消融和逐族结果](round1.md) · [预设方案](plan.md) · [相关工作](related.md) · [历史诊断](historical.json)

## 首轮复现

沿用 B43 的 Python 环境。从 OccLoop 根目录运行。使用存档时只需运行 b44.py 和测试。全部重建会覆盖结果，建议另用工作副本。新运动渲染使用 B43 已保存的 V003 投影，无需重新标定。已保存分片会跳过，强制重建可在两条 bank 命令后添加 --overwrite。

~~~sh
python b44_forensics.py
python b44_bank.py dev
python b44_evidence.py
python b44_model.py
python b44_bank.py test
python b44.py
python -m unittest -q test_b44
~~~

[轨迹与图像](../b44_bank.py) · [十种运动证据](../b44_evidence.py) · [训练](../b44_model.py) · [配置](model.json) · [权重](ranking.pt) · [单次推理](../b44_policy.py) · [配对计分](../b44.py) · [核验](../test_b44.py)

run000–011 是开发集补充，另使用 b43/run88–123。run012–023 选择训练轮次，run024–035 校准参数，run036–055、056–075、076–095、096–115 为四种新运动测试。各 NPZ 的 frames 依次存入口五对、出口五对、第一对窗口观测、第二次窗口取图的四个版本，视角、轨迹、运动约束、种子、提取值、分离值、真值和预抽名单同时存档。[设计](design.npz) 区分 seed 和 common。评测文件 [policy.npz](policy.npz) 每一行测量只使用四个版本之一，−1 表示缺失。allow8 与 allow10 分别记录两种候选集中六个身份排列是否存在。输出字段名称和汇总参见 [results.json](results.json)。
