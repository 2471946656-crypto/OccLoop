# 从公开数据独立检查 B45.18

[主结果](README.md) · [前置设计](plan.md) · [分片字段说明](method.md) · [补充压力设计](probe.md) · [变速修正的检出和复算](repair/replay.md)

## 版本顺序

1. [84f35b0](https://github.com/zhegu-sky/OccLoop/commit/84f35b04ef6d900e60c5c47c1ff9e61a70195c13) 在主试验采样前记录模型、条件、68 项比较和保护条件。
2. [54034ea](https://github.com/zhegu-sky/OccLoop/commit/54034eae4b927d5fb5478a03fdda86bd1d4462b6) 公开 480 组拟合及 240 组开发的原图、系数、开发组结果与强对照名单。train.json 固定主实验的决策和评分代码。
3. [主试验预测封存](https://github.com/zhegu-sky/OccLoop/commit/65098a231c3d53711112f828c3cd30c28d5de9ba) 记录 960 个测试组的 96 个相机分片和 96 个回答分片。每个回答同时包含两种上报结果。此时没有主评分表。
4. [运动变化补充设计](https://github.com/zhegu-sky/OccLoop/commit/6145b8b161c27b1019d0f10bf3b143602e72ac9e) 在主试验正式评分前记录额外新组的有界运动扰动、公式模板和 36 项单独比较。
5. [额外 400 组预测封存](https://github.com/zhegu-sky/OccLoop/commit/e7934e2239d4cdc375d8433056de0a958252cec6) 保存两种运动条件下完整模拟输入和回答。
6. [变速复验揭示及部件分解](https://github.com/zhegu-sky/OccLoop/commit/1972b6a4f753b17ae8fb9bf96327b7410a2e8d6e)公开变速样本的身份评分和失败条件。
7. [保留严格几何及原数值容差两种计算](https://github.com/zhegu-sky/OccLoop/commit/9c49411e2a3e54f74a70669ee6b9e933c7040786)修正复算程序对前置判据的实现差异，保留[敏感性结果](contact.md)。此前的图像、模型、选时、回答和评分程序不变。
8. [完整复算与检出程序](https://github.com/zhegu-sky/OccLoop/commit/cf16b475cadd104d053b3bda2b95e0a62116ab68)保存全部几何差异，按封存时字节准备独立工作目录。
9. [变速修正与简单规则对照](repair/replay.md)使用第三批独立留出组。该页提供另行封存的方案、原始预测、结果与复算顺序。下方固定版本的命令只针对前两次试验。

预测和评分由不同进程执行。知道生成规律的人仍可用公开轨迹信息求出身份。提交顺序和摘要提供可检查的时间顺序，无法替代第三方盲测。保护性核验使用另写的轨迹、成像、路径和统计计算，并复用早期研究的参考实现，仍属同一项目内部复核。

## 轻量复查

只看主结论时，不必下载所有相机图。取 [b4518_stats.py](../../b4518_stats.py) 及 `b45/timing/` 下的 `develop.json`、`compare.json`、`summary.json`、`groups.npz`、`conditions.csv`、`retention.csv`、`results.csv`、`contrasts.csv`，保留相对路径。在有 NumPy 的 Python 环境运行 `python -B b4518_stats.py` 即可从组级汇总重算 68 项检验和重采样摘要。它不能从表格证明原图与决策相符。只演示逐帧选时可按[五文件示例](online.md)操作。

## 检出范围

完整仓库包含较多历史记录。也可在空目录用 Git 的部分检出只取得所需的代码和数据。以下为 Linux 示例，固定到全量复算和检出工具发布时的版本。后续的说明文件可从本页查看。Windows 检出请保留 LF 行尾，以便核验字节摘要。

```sh
git init -q
git remote add origin https://github.com/zhegu-sky/OccLoop.git
git config remote.origin.promisor true
git config remote.origin.partialclonefilter blob:none
git config core.autocrlf false
git -c protocol.version=2 fetch --no-tags --depth=1 --filter=blob:none origin cf16b475cadd104d053b3bda2b95e0a62116ab68
git sparse-checkout set --no-cone --stdin <<'PATHS'
/*.py
/b45/timing/
/b45/**/design.npz
/b45/arrow/model.json
/b45/arrow/ties.json
/b45/reference/recover.py
/b45/reference/online.py
/b45/reference/calibration.json
/b45/value/model.json
/b45/gain/model.json
/b45/gain/fit/bound.json
/b45/gain/fit/J_labels.npz
/b45/gain/fit/R_labels.npz
/b45/gain/fit/T_labels.npz
PATHS
git checkout --detach FETCH_HEAD
```

### 先还原封存时的文件字节

独立回读发现 11 个上游 Python 源文件在原工作区只有最后一行以 CRLF 结尾，GitHub 中为 LF。运行逻辑一致，但原始 SHA-256 不同。[检出程序](../../b4518_checkout.py)在 Git 工作树以外的新目录中重建精确字节。它校验原 setup.json 与 49 个前置文件的摘要，只有追加一个回车能精确恢复预先锁定的摘要时才作该转换，其他不匹配会报错。它不改检出目录、模型或任何评分表。以下命令从刚检出的仓库根目录开始。

主试验与补充试验均在本机使用已有 CPU 环境。复算要求启用 Python 断言。若只需读表，[分组统计复算程序](../../b4518_stats.py)只依赖 NumPy 和此目录主试验表格。复核相机图像和原始对照程序需满足上游模块的依赖。

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --only-binary=:all: numpy==2.5.5 opencv-python-headless==4.11.0.86 Pillow==11.3.0 mujoco==3.3.7
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B b4518_checkout.py ../occloop-b4518-review
cd ../occloop-b4518-review
main=8728121d60347b35dc3452ca988f81dcf0a674ca6f25991684d7b26be5476931
stress=ba3002d1c9870d592cc0c70800288029cc7d27915f1332547f67e2a74a9fc7f3
python -B -m unittest -v test_b4518 test_b4518_extra test_b4518_margin test_b4518_checkout
python -B b4518_stats.py
python -B b4518_score.py test --lock "$main"
python -B b4518_mechanism.py --lock "$main"
python -B b4518_view.py
python -B b4518_probe.py verify
python -B b4518_challenge.py --lock "$stress"
python -B b4518_breakdown.py
```

长程核验在上述基础上再做以下计算。各审计程序可先用 `--law F --stop 1` 只处理首个分片。完整核验需要较长 CPU 时间，`--law F --stop 1` 不适用于逐帧计时程序。检查程序将与公开数据逐项比较。复核程序按原字节核对 optics.json、replay.json 与 probe/review.json。计时时延随负载变化，默认不改写已发表的耗时。跨平台浮点尾数可能不同。连续量最大误差、分支是否相同和像素能否逐个复现须分别判断。

```sh
python -B b4518_optics.py test --lock "$main"
python -B b4518_audit.py test --lock "$main"
python -B b4518_countercheck.py --lock "$stress"
python -B b4518_runtime.py
```

### 实际核对范围

在本机原工作区中，光学、路径与变速复核跑过全部分片，得到 [optics.json](optics.json)、[replay.json](replay.json)、[probe/review.json](probe/review.json)。主试验在原容差下所有离散决定复现。采用更严格的数值判据则有 [15 处路径差异](contact.md)。变速复验中，两种几何口径均未出现路径或回答差异。

另外从 GitHub 拉取 cf16b47，在独立目录校验 49 个上游文件并还原 11 个末行回车。核对上述 B45.18 的 26 项单元测试、两份样例的逐帧与整包程序、组级统计、主评分、成对反例、离线页面重建、变速输入摘要、变速评分与部件分解，共 12 条命令。所有命令通过，已公布的表格未改动。重建初始设计后，design.npz 和 setup.json 摘要相同。在单独的新生成目录，仅重渲染首个 40 组拟合分片（`python -B b4518_camera.py fit --law F --stop 1`），与 [F_00_raw.npz](fit/F_00_raw.npz) 逐字节相符，SHA-256 为 `d8fdae8748cee28d3ecfa286ef209ffecd61f70c6a2fa758d109e9459fd7c418`。此次回读没有重新训练模型。核对仅依赖本项目提供的仿真条件，未在独立机构或实机复现。

## 从头生成而不改动证据

从上述 Git 检出目录另建只含依赖和方案的生成目录。`--inputs-only` 只保留之前的设计与模型、本轮源码、两个方案和逐帧实现，排除本轮训练产物与图像。下面的命令依赖上一步输出，顺序运行。主预测与压力预测分别封存后，可用新打印的 SHA-256 作为上面两次评分的参数。压缩包和整个预测摘要的逐字节一致性取决于运行平台，核验旧实验优先使用已公开的数据。

```sh
python -B b4518_checkout.py --inputs-only ../occloop-b4518-generate
cd ../occloop-b4518-generate
python -B b4518_camera.py prepare
python -B b4518_camera.py fit
python -B b4518_camera.py dev
python -B b4518_run.py fit
python -B b4518_run.py dev
python -B b4518_score.py dev
python -B b4518_run.py train-lock
python -B b4518_camera.py test
python -B b4518_run.py test
python -B b4518_run.py test-lock
python -B b4518_probe.py make
```

重新生成时主方案、冻结权重和上游模型有版本检查。补充试验和逐帧程序针对公开的主模型版本。如果新环境生成的 train.json 字节摘要不同，补充造数步骤将主动中止。需要保留差异记录，不能把一次新训练误称为对同一版本的复核。

## 数值核验粒度

- [分组记录](groups.npz)保留所有 960 组。按组取同一个 keep，汇总相机、运动、两个世界、执行条件与四个错检时刻。主表每个 R/M 单元的 110,592 次强制作答来自 864 组。抽样单位始终是组。
- [独立光学核对](optics.json)用复数轨迹、另一种投影和积分方法核验图像，并检查压缩后共享编号的像素严格相同。[独立推断核对](replay.json)由图像计算时刻、角度、身份标签、路径和两列条件回答。代码采用另一种相机估计和几何穷举。只在逐项相同的完整输入上复用计算。独立的直接几何与已封存的数值过滤器在接触边界会出现细小差别。[两种计算](../../b4518_margin.py)并列保留，另见[对照敏感性](contact.md)。
- [配对差](contrasts.csv)中，net、lower、upper 对同图终点以“对”为单位，对身份终点以“1/20 个错误”为单位。gain_pp、lower_pp、upper_pp 为百分点。双侧符号检验检查非平局组的胜负偏向，描述性区间检查平均差的方向，不将二者混为一个检验。
- [压力数据](probe/)中，N 为匀速参照，S 为有限加减速，两者在同一批新的 400 组上配对。按相同 360 组推断。单独的[第二份计算](../../b4518_countercheck.py)核验有界运动、读出、公式模板和所有 36 项判断。
- [描述性分解](../../b4518_breakdown.py)从两份组表计算更换选时和更换身份读出的两种顺序，并逐个核对压力复验的关键动作、144 个结果单元、960 个分层单元和 320 个保护检查单元。`--write` 只在首次生成 [breakdown.csv](breakdown.csv) 和 [probe/switches.csv](probe/switches.csv) 时使用。没有新增显著性检验。
