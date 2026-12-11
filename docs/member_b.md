# 成员 B：四类手势分类与实验评估报告

报告日期：2026 年 12 月 6 日。

已完成两种关键点分类方法、按参与者划分数据、统一关键点提取、开发组错例复核以及冻结规则后的留出测试。位置法的测试正确率为 **85.5%**，夹角法为 **84.5%**。成员 A 的摄像头与关键点跟踪代码现已合并；分类器接口样例和单元测试可离线运行。真实摄像头上的检测、分类贴合和双手场景仍需实际设备验收。自动化测试验证程序行为，不能代替真实图像识别效果评估。

## 一、实验目标与数据来源

本实验识别四类静态手势：张开手掌（`palm`）、握拳（`fist`）、单伸食指（`one`）和剪刀手（`peace`）；无法可靠判断时输出待判定（`unknown`）。

实验采用 [cj-mills 提供的 HaGRID 30k/384p 镜像](https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p)。该镜像是原始 HaGRID 的缩小分辨率子集，保留了参与者 `user_id` 与归一化手部标注框，不属于 HaGRIDv2。原始作者为 Alexander Kapitanov、Andrey Makhlyarchuk 和 Karina Kvanchiani，缩放整理者为 cj-mills。数据再分发应遵循镜像标注的 CC-BY-SA-4.0 及原数据集许可。

从 7,051 张符合条件的图像中，先按参与者划分，再使用随机种子 42 抽样。参与者划分时测试比例为 0.3，随后两组均按每类 50 张进行平衡抽样，因此最终两组图像数量相等。每张图像只选择一只属于四类手势的目标手；允许图像中另有标为 `no_gesture` 的非目标手。

| 数据组 | 每类图像数 | 图像总数 | 参与者数 |
| --- | ---: | ---: | ---: |
| 开发组（调试组） | 50 | 200 | 181 |
| 留出测试组 | 50 | 200 | 173 |

两组参与者交集为 **0**。四个源类别与项目标签一一对应。400 张图像属于小规模预实验，不代表整个 HaGRID 数据集。

## 二、分类方法与接口

输入为一只手按 MediaPipe 编号排列的 21 个关键点，以及对应图像的宽、高。关键点的 `x`、`y` 必须是相对于图像宽、高的归一化坐标；程序先恢复像素比例再计算几何量。支持字典、坐标序列以及带有 `x`、`y` 属性的对象。可以传入 `z`，但两种方法均不使用深度值。

两种方法均使用食指、中指、无名指和小指的伸展状态组合判别类别，暂不使用拇指。此设计可能将仅伸拇指等非目标手势判为握拳，应作为方法局限保留。两种方法具有图像平面内旋转与镜像不变性，但不能消除出平面旋转、遮挡和透视投影的影响。

### 位置法

计算“指尖到手腕的距离减去近端指间关节（PIP）到手腕的距离”，再除以手腕到中指掌指关节（MCP）的距离。

- 大于 0.15：伸展。
- 小于 -0.05：弯曲。
- 其余情况：状态不确定。

### 夹角法

计算 PIP 与远端指间关节（DIP）的内角。

- 两个角均不小于 160°：伸展。
- 任意一个角不大于 120°：弯曲。
- 其余情况：状态不确定。

任一所需手指状态不确定，或伸展组合不属于四类手势时，输出 `unknown`。退化几何也输出 `unknown`；关键点数量错误、图像尺寸无效或坐标非有限值会触发 `ValueError`。

这些阈值起初为经验默认值。完成开发组复核后，未调整阈值，直接冻结基线；测试后也未调参或修改源标签。

### 成员 A 调用示例

```python
from gesture_recognition.classification import classify_gesture
label = classify_gesture(hand.landmark, frame.shape[1], frame.shape[0], method="angle")
```

摄像头程序应分别对每只手调用，并把结果显示在对应手附近。宽、高必须与关键点所属图像一致；像素坐标应先除以图像尺寸。建议显式指定方法；默认方法仍为夹角法，未因测试结果改变。

## 三、关键点提取与评价规则

关键点由 MediaPipe 0.10.21 提取，使用静态图像模式、最多两只手及 0.5 的最低检测置信度。两种分类方法使用完全相同的缓存关键点。

缓存 JSON 以 `image_id` 为索引，记录 `width`、`height`、`mirrored` 和 `hands`。每只手包括归一化关键点、包围关键点的像素标注框 `bbox`，以及原始 `mediapipe_handedness`。图像未进行镜像翻转；原始左右手标签遵循 MediaPipe 的自拍镜像假设，并非校正后的解剖侧别，分类不使用该字段。详见 [MediaPipe Hands 官方说明](https://chuoling.github.io/mediapipe/solutions/hands.html)。

用目标标注框与检测框之间的交并比（IoU）选择最大匹配，最低 IoU 为 0.1。没有达到阈值的手计为漏检。空 `hands` 表示已执行检测但未检测到手；缺少缓存项属于流程错误，不能计为漏检。关键点包围框与人工标注框可能不同，匹配阈值已在测试前冻结。

评价分别记录认对、错分、待判定和漏检，四项之和必须等于实际样本数。

**总体正确率 = 认对图像数 ÷ 全部评价图像数。**

待判定和漏检都计入分母。本实验每张图像只有一个目标，因此报告图像级正确率；若今后对同一图像的多个目标分别计数，应改称目标手级正确率。

## 四、开发组结果与错例复核

首次运行完成全部 400 张图像的关键点提取，仅先评价开发组。两种方法均采用原默认阈值。

| 方法 | 认对 | 错分 | 待判定 | 漏检 | 总数 | 正确率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 位置法 | 186 | 1 | 2 | 11 | 200 | 93% |
| 夹角法 | 186 | 1 | 2 | 11 | 200 | 93% |

共复核 16 张独立错例图像，涉及 28 条“方法—图像”失败记录。复核依据包括原图中的目标框、检测框、关键点叠加图、局部放大图和手指几何数值。

| 发现 | 证据 | 处理 |
| --- | --- | --- |
| 完全没有检测到手 | 9 张图像 | 保留漏检；小目标、光照和模糊仅为可能因素，不能据此确认因果。 |
| 只检测到非目标手 | 2 张图像，目标 IoU 为 0 | 匹配规则正确排除了另一只手，保留漏检。 |
| 目标匹配 | 189 个匹配，最低 IoU 为 0.369，无第二个候选达到 0.1 | 保留匹配阈值；汇总检查不等于逐张目视检查所有成功样本。 |
| 位置法待判定 | 两个弯曲手指的径向差约为 -0.03 | 保留不确定区间；仅为恢复两个样本而改阈值需要更广泛验证。 |
| 夹角法待判定 | 无名指角度位于不确定区间；一只弯曲小指在二维投影中近似伸直 | 保留规则；单纯放宽弯曲阈值不能解决投影问题。 |
| 两方法共同错分 | 标为单伸食指的图像中，缓存中指也呈伸展状态 | 记录疑似关键点定位误差，保留原标签。 |

复核未改变标签、数据划分、分类阈值或匹配阈值。重复开发组评价与首次结果完全一致。冻结记录保存了源代码、输入文件的 SHA-256 及检测参数。

## 五、冻结后的留出测试结果

打开测试预测前，已核对全部冻结源代码和输入文件的 SHA-256。两种方法使用相同的测试图像、检测缓存及匹配规则。测试后没有调参或重新标注。

| 方法 | 认对 | 错分 | 待判定 | 漏检 | 总数 | 正确率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 位置法 | 171 | 2 | 2 | 25 | 200 | **85.5%** |
| 夹角法 | 169 | 2 | 4 | 25 | 200 | **84.5%** |

| 真实手势 | 样本数 | 位置法认对 | 位置法正确率 | 夹角法认对 | 夹角法正确率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 张开手掌（palm） | 50 | 45 | 90% | 45 | 90% |
| 握拳（fist） | 50 | 40 | 80% | 40 | 80% |
| 单伸食指（one） | 50 | 45 | 90% | 43 | 86% |
| 剪刀手（peace） | 50 | 41 | 82% | 41 | 82% |

位置法多认对 2 张，差异为 1 个百分点。该小规模预实验不足以证明位置法具有稳定优势。正式汇报本次实验时应引用留出测试结果，而不能将开发组的 93% 当作测试效果。

检测是当前最大的可测失败来源：22 张测试图像完全没有检测到手，另有 3 张检测到了手但未匹配目标。175 个匹配目标中，位置法认对 171 个，夹角法认对 169 个；这些条件统计不能替代以全部 200 张图像为分母的总体正确率。

### 测试错例分析

全部错分和待判定涉及 6 张已匹配目标图像，其叠加图已目视复核：

- 一张握拳、一张剪刀手图像的缓存手指状态分别接近单伸食指和张开手掌，导致两种方法共同错分。
- 两张单伸食指图像的角度落入夹角法不确定区间。
- 两张剪刀手图像的投影手指状态错误或不明确。

上述现象提示关键点定位和二维投影的局限，但不据此修改源标签。60 条失败的“方法—图像”记录均附有说明。检测失败根据缓存确认，并明确注明未逐张目视判断具体原因。

测试集已经被查看。更高分辨率、不同检测参数等改进应在后续实验中使用新的留出数据验证，不能继续用本测试集调参后声称其仍是未见测试集。

## 六、成员 A 交付与验证

`tests/fixtures/gesture_samples.json` 提供每类一个成功的开发组样本，包含输入关键点和两种方法的预期输出。

```bash
MPLCONFIGDIR=data/processed/matplotlib PYTHONPATH=src .venv/bin/python scripts/verify_classifier_interface.py
```

已将全部 189 个成功匹配的开发组目标分别转换为真实 MediaPipe protobuf 对象，并与缓存字典输入比较；两种方法输出全部一致。另有 4 个交付样本、共 8 项接口检查通过，5 项自动化测试也全部通过。`pip check` 未发现依赖冲突。

上述检查验证了输入表示的一致性。成员 A 的摄像头程序已在 `src/gesture_recognition/tracking/camera.py`；已下载并核验 `models/hand_landmarker.task`，完成保存图像上的视频检测接口及分类导出联调；当前环境没有可用摄像头设备，因此镜像左右手标签、连续运动和真实双手显示仍需实机验收。该项是当前未完成的主要验收工作。

## 七、环境与复现步骤

项目现统一配置 A、B 使用 Python 3.12；本次本地 `.venv` 使用现有 Python 3.12。依赖使用 `opencv-contrib-python==4.10.0.84`，该包提供 `cv2` 并满足 MediaPipe 需要，避免两个 OpenCV 包互相覆盖。

从仓库根目录运行。Linux/macOS 使用 `export PYTHONPATH=src`；PowerShell 使用 `$env:PYTHONPATH = "src"`。

```bash
export PYTHONPATH=src
export MPLCONFIGDIR=data/processed/matplotlib
.venv/bin/python -m gesture_recognition.prepare_hagrid data/raw/downloads/hagrid-sample-30k-384p.zip
.venv/bin/python -m gesture_recognition.extract data/processed/hagrid_pilot/split.csv data/processed/hagrid_pilot/landmarks.json --image-root data/raw/hagrid_pilot
.venv/bin/python -m gesture_recognition.experiment evaluate data/processed/hagrid_pilot/split.csv data/processed/hagrid_pilot/landmarks.json data/processed/hagrid_pilot/development_results --split development
# 以下命令复现已冻结基线的测试结果，不用于继续调参。
.venv/bin/python -m gesture_recognition.experiment evaluate data/processed/hagrid_pilot/split.csv data/processed/hagrid_pilot/landmarks.json data/processed/hagrid_pilot/test_results --split test --min-iou 0.1
.venv/bin/python -m unittest discover -s tests -v
```

原始压缩包约 1 GB，可从[镜像下载地址](https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p/resolve/main/hagrid-sample-30k-384p.zip)获取；准备程序使用镜像 LFS 元数据中的 SHA-256 验证文件。

自备数据时，清单采用以下字段：

```csv
image_id,image_path,participant_id,label,x1,y1,x2,y2
```

每行代表一个目标，编号必须唯一；路径相对于 `--image-root`。框坐标使用原图像素，面积须为正。必须保留真实参与者编号，不能用图像编号代替。转换源标注时保留原始文件，并记录版本、来源和类别映射。

```bash
python -m gesture_recognition.experiment split data/processed/manifest.csv data/processed/split.csv --seed 42 --test-fraction 0.3 --per-class 50
```

`--per-class 50` 是本次预实验配置，并非团队事先规定的正式样本量。省略该参数可保留参与者划分后的所有可用样本；若某组某类数量不足，程序报错。划分与样本量应在查看测试预测前确定，不能搜索正确率更高的划分。

## 八、交付文件

导出的结果表使用 UTF-8 BOM 编码，便于常见表格软件识别。程序接口、原始类别代码及用于复现的机器字段保持稳定。

| 文件或目录 | 内容 |
| --- | --- |
| `src/gesture_recognition/classification.py` | 冻结分类函数与共享接口 |
| `data/raw/hagrid_pilot/` | 400 张图像及四类原始标注 |
| `data/processed/hagrid_pilot/split.csv` | 参与者与样本划分清单 |
| `data/processed/hagrid_pilot/landmarks.json` | 统一关键点缓存 |
| `data/processed/hagrid_pilot/provenance.json` | 数据来源与抽样信息 |
| `data/processed/hagrid_pilot/environment-lock.txt` | 本次运行的实际依赖版本 |
| `development_results/`、`test_results/` | 逐图预测、分类汇总和运行参数，均位于上述处理数据目录下 |
| `development_review/annotated_failures.csv`、`test_review/annotated_failures.csv` | 错例解释，位于上述处理数据目录下 |
| `development_review/frozen_baseline.json` | 测试前冻结记录 |
| `test_results/baseline_verification.json` | 测试前源代码及输入哈希核验记录 |
| `tests/fixtures/gesture_samples.json` | 成员 A 接口样本 |
| `data/processed/hagrid_pilot/reports/` | 面向汇报的中文结果表与错例表 |

`predictions.csv` 保存目标编号、路径、真实类别、方法、预测、结果及 IoU。`summary.csv` 保存四类和总体计数，正确率采用 0～1 小数。原始 `failure_review.csv` 是待填写工作表，已复核解释另存于 `annotated_failures.csv`，防止重新评价时覆盖人工说明。

历史冻结记录中的 `test_predictions_examined: false` 表示冻结当时尚未查看测试结果；后续核验记录表示测试已经完成。用于审计的冻结记录、源代码快照和输入哈希保持原样。

开发组错例图为 `development_review/failures_1.jpg` 至 `failures_3.jpg`；测试组已匹配错例图为 `test_review/failures_1.jpg`。红框为标注目标、青框为检测框、黄线为缓存骨架。`development_review/wrong_prediction_crop.png` 为局部放大图，放大不能增加原图细节。

本报告所列 400 张预实验图像、划分清单、关键点缓存和详细结果目前未包含在仓库中；仅克隆代码不能复现该组结果。独立复现前需取得这些文件，或按本节从数据源重新准备。运行 `python scripts/check_assets.py` 可快速检查本地资源是否齐全。若团队要求所有成员只通过 GitHub 共享，应将可再分发的必要数据和复现产物纳入仓库或 Git LFS，并确认许可与仓库容量后再提交。


重新导出中文汇报表和图例：

```bash
.venv/bin/python scripts/export_reports.py
PYTHONPATH=src .venv/bin/python scripts/review_development.py
PYTHONPATH=src .venv/bin/python scripts/review_development.py --split test
```

绘图默认使用本机 Noto CJK 字体；其他环境可用 `--font` 指定支持中文的字体文件。导出表中的逐图预测、计数及正确率与原始结果一致。原始结果及冻结记录保留用于追溯，汇报文件位于 `reports/`。


提交版本已将代码注释、帮助说明和错误提示统一为中文，因此源文件字节哈希与原始冻结快照不同。分类规则、检测参数与数据未改变；已逐项复核开发组和测试组的全部预测及汇总，均与原始冻结结果一致。历史冻结记录保留原样。


## 九、跟踪与分类联调记录（2026 年 12 月 10 日）

本次从团队 `feature/stage1` 集成分支开展联调。跟踪代码原来仅在绘制时调用分类器，保存的 JSON 没有预测类别。现将逐手分类集中到 `classify_sample`，在每只手中新增可选 `gesture` 字段，显示与导出读取同一结果。未启用分类器时不写入该字段，原有关键点字段与坐标约定不变。

`draw_sample` 按当前检测顺序传入对应关键点和分类标签，手数不一致时明确报错。无手帧不复用前一帧标签。`hand_index` 仍仅表示当前帧顺序，不代表跨帧跟踪编号。

| 验证项 | 结果与范围 |
| --- | --- |
| 四类输入与共享接口 | 4 个已保存样本、8 项检查通过 |
| 双手不同手势及顺序交换 | 使用构造的检测结果，位置法和夹角法均保持逐手对应；绘制调用已核验 |
| 无手帧 | 不调用绘制，不沿用前一帧结果 |
| 保存与重算 | 导出图像与输入一致，JSON 预测与同组关键点离线重算一致 |
| 禁用分类与手数不一致 | 清除旧预测；绘制手数不一致时拒绝处理 |
| 自动化测试 | 原有 5 项加新增 5 项，共 10 项通过 |
| 真实检测模型兼容性 | MediaPipe 0.10.21、OpenCV 4.10.0、Python 3.12，在 CPU 上完成视频模式检测 |
| 保存图像的视频接口 | 使用仓库的 c_hand_01.jpg 作为两帧输入，两帧均检测到一只手；分类、叠加和导出链路通过 |
| 实时摄像头验收 | 当前环境没有摄像头设备，仍待实机测试 |

构造双手样例只验证程序对应关系，不能证明检测模型在真实双手场景的效果。同一图像重复两帧只验证视频接口，不能证明连续运动跟踪效果。实时跟踪模块使用 Tasks 视频模型及 0.6 检测阈值，离线实验使用 Solutions 静态检测及 0.5 阈值；原测试正确率不能直接视为实时摄像头正确率。本次未修改冻结分类函数。

复现离线联调：

```bash
export PYTHONPATH=src
export MPLCONFIGDIR=data/processed/matplotlib
python scripts/download_assets.py --assets camera
python -m unittest discover -s tests -v
python scripts/verify_classifier_interface.py
python scripts/verify_tracking_pipeline.py
python scripts/verify_tracking_pipeline.py --method position
```

脚本使用仓库已有保存图像，不访问摄像头。可用 `--image` 指定其他图像；结果保存于受 Git 忽略的 `data/processed/tracking_integration/`。若未检测到手则明确失败，不将空结果当作分类验证通过。

实机验收时运行：

```bash
python -m gesture_recognition.tracking.camera --classifier gesture_recognition.classification:classify_gesture
```

依次检查无手、本人左手、本人右手、双手不同手势、双手移出画面，并保存同名图像与 JSON。检查每只手的 `gesture` 与显示标签一致，关键点复画对应原图。左右手标签须用实际左右手核对；必要时使用 `--swap-handedness`，改变镜像设置后重新核对。
