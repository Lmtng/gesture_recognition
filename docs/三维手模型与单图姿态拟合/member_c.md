# 成员 C：NIMBLE 单图手部姿态拟合实验记录

记录日期：2026 年 12 月 10 日  
当前阶段：完成一个自采样例的关键点约束姿态拟合；结果是单视图二维投影拟合，不代表具有真实深度标注的三维测量。

## 一、交付概况

| 交付项          | 文件或位置                                                                 | 状态                               |
|--------------|-----------------------------------------------------------------------|----------------------------------|
| 图像到模型关节对应表   | [`landmark_mapping.csv`](landmark_mapping.csv)                        | 已整理，21 个 MediaPipe 点对应 NIMBLE 关节 |
| 样例原图         | `data/raw/c_samples/c_hand_01.jpg`                                    | 已采集                              |
| 样例清单         | `data/processed/c_sample/manifest.csv`                                | 已生成                              |
| 样例关键点        | `data/processed/c_sample/landmarks.json`                              | 已生成，记录 21 点                      |
| 拟合脚本 | `NIMBLE_model/fit_from_landmarks.py` | 已运行，支持姿态拟合与固定姿态基线 |
| 对照图脚本 | `NIMBLE_model/compare_fit.py` | 已运行，检查两组样本和关节映射一致后生成对照图 |
| 姿态参数和整体变换 | `NIMBLE_model/output/c_sample_fit/c_hand_fit_report.json` | 已生成，含 30 维姿态参数、相机旋转、尺度、平移和关节映射 |
| 基线参数 | `NIMBLE_model/output/c_sample_before/c_hand_before_report.json` | 已生成，姿态参数固定为零，只优化整体变换 |
| 拟合网格与材质 | `NIMBLE_model/output/c_sample_fit/c_hand_fit_skin.obj`、同目录 `.mtl` 与贴图 | 已生成 |
| 基线网格与材质 | `NIMBLE_model/output/c_sample_before/c_hand_before_skin.obj`、同目录 `.mtl` 与贴图 | 已生成 |
| 前后逐点误差 | `NIMBLE_model/output/c_sample_before/c_hand_before_landmarks.csv`、`NIMBLE_model/output/c_sample_fit/c_hand_fit_landmarks.csv` | 各含相同的 21 个对应点 |
| 前后误差汇总 | `NIMBLE_model/output/c_sample_comparison/c_hand_comparison_metrics.json` | 已生成，含均值、RMSE 和改善幅度 |
| 关键点投影前后对照 | [`关键点投影前后对照.png`](关键点投影前后对照.png) | 已生成，同一原图、同一批观测点和映射 |
| Blender 拟合后网格叠图 | [`前后对照叠图.png`](前后对照叠图.png) | 已保存，展示拟合后网格与原图叠加 |

## 二、样例输入

样例编号为 `c_hand_01`，由成员 C 自行采集。图像为 3264 × 2448 像素，清单类别为 `palm`，JSON 记录的手侧为 `Right`，镜像状态为 `false`。拟合程序直接读取 JSON 关键点；Blender 叠加时使用对应原图。

输入文件：

- 原图：`data/raw/c_samples/c_hand_01.jpg`
- 清单：`data/processed/c_sample/manifest.csv`
- 关键点：`data/processed/c_sample/landmarks.json`

原图和 JSON 是复现同一拟合样例所需的输入。`.gitignore` 已仅为这三个样例文件增加例外；推送前仍应核对仓库可见范围和团队共享约定。

## 三、NIMBLE 模型与关节对应

本实验使用 [NIMBLE 官方代码仓库](https://github.com/reyuwei/NIMBLE_model)及其单独提供的模型资产。项目目录中的 `NIMBLE_model/assets/` 包含：

- `NIMBLE_DICT_9137.pkl`
- `NIMBLE_TEX_DICT.pkl`
- `NIMBLE_MANO_VREG.pkl`
- `NIMBLE_TEX_FUV.pkl`

这些资产合计约 749 MB，不随普通 Git 提交上传；其他成员需按官方说明取得资产。`NIMBLE_model/output/rand_0_*` 是 demo 示例输出，用于检查模型能否生成网格，不是本次照片拟合结果。

MediaPipe 有 21 个手部点，NIMBLE 骨架有 25 个关节。拇指按编号对应；食指、中指、无名指和小指各跳过一个额外的掌内掌骨基点，即 NIMBLE 关节 5、10、15、20。完整对应见[关节映射表](landmark_mapping.csv)。当前拟合使用的 NIMBLE 关节编号序列为：

```text
0, 1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 24
```

## 四、拟合设置与结果

拟合时固定形状参数为 20 维零向量、纹理参数为 10 维零向量；优化 NIMBLE 的 30 维姿态参数，并同时优化整体旋转、尺度和平移。程序使用三个初始整体朝向，每个朝向运行 500 次 Adam 优化（Adaptive Moment Estimation，一种自适应梯度优化方法），按二维关键点投影误差选择结果。拟合期间关闭碰撞处理；最终 OBJ 使用 NIMBLE 纹理输出。

实际运行环境为 Python 3.8.20、PyTorch 2.4.1、PyTorch3D 0.7.8。本次运行使用 CPU。执行的解释器为 `D:\software\anaconda3\envs\nimble\python.exe`；其他成员应以自己的 `nimble` 环境运行，并记录实际版本。

| 指标 | 固定零姿态基线 | 姿态拟合后 |
| --- | ---: | ---: |
| 输入图像 | 3264 × 2448 像素 | 3264 × 2448 像素 |
| 有效对应点 | 21 | 21 |
| 平均二维像素误差 | 126.34 px | 32.50 px |
| 二维像素误差 RMSE | 153.91 px | 44.88 px |

平均误差下降约 93.84 px（74.28%）。拟合后最大偏差是 MediaPipe 0 号腕点，约 111.60 px；逐点值见两份 CSV。对照图中的绿色为观测关键点，蓝色为 NIMBLE 关节投影，连线表示位置残差。指标由同一原图的 21 个有效点计算；对照图脚本会检查前后 CSV 的目标坐标及关节编号一致。CSV 坐标保留两位小数，因此汇总值与完整精度参数报告可能有不到 0.01 px 的舍入差异。

平均误差是 21 个点的欧氏像素距离平均值；RMSE（root mean square error，均方根误差）是像素距离平方的均值再开平方。逐点值分别见基线和拟合后的误差 CSV。这是单个样例的结果，不是多样本准确率或模型泛化评估。

Blender 中观察到拟合网格的掌面与手指方向总体接近原图，但腕部和小指根部仍有偏差。`前后对照叠图.png` 展示拟合后的 Blender 网格与原图；`关键点投影前后对照.png` 展示同一批 21 个观测点的拟合前后二维骨架投影。基线定义为姿态参数全零、只优化整体旋转、尺度和平移；拟合后同时优化姿态参数和整体变换。该基线用于衡量增加关节姿态拟合后的投影误差变化，不把随机 demo 姿态作为比较基线。

单张 RGB 图像只能约束二维投影，无法唯一决定各关节的深度。MediaPipe 关键点本身也可能有定位误差；本次 JSON 没有逐点置信度字段。因此该结果应表述为“基于单张图像关键点的初步姿态拟合”，不能称为真实三维姿态真值。

## 五、复现步骤

1. 克隆本项目，并取得 NIMBLE 官方代码及上述模型资产。将模型资产放在 `NIMBLE_model/assets/`。
2. 激活已经验证可运行 NIMBLE 的 Conda 环境。需安装与环境匹配的 PyTorch、PyTorch3D、NumPy、OpenCV 和 trimesh；PyTorch3D 版本需与 Python 和 PyTorch 兼容。
3. 在 PowerShell 中进入 NIMBLE 目录并运行：

   ```powershell
   conda activate nimble
   cd NIMBLE_model
   python -B .\fit_from_landmarks.py ..\data\processed\c_sample\landmarks.json c_hand_01 --steps 500 --freeze-pose --output output\c_sample_before --tag c_hand_before
   python -B .\fit_from_landmarks.py ..\data\processed\c_sample\landmarks.json c_hand_01 --steps 500
   python -B .\compare_fit.py
   ```

   基线写入 `NIMBLE_model/output/c_sample_before/`，姿态拟合结果写入 `NIMBLE_model/output/c_sample_fit/`。误差汇总写入 `NIMBLE_model/output/c_sample_comparison/c_hand_comparison_metrics.json`，关键点投影对照图写入 `docs/三维手模型与单图姿态拟合/关键点投影前后对照.png`。每个 OBJ 的 `.mtl`、diffuse、normal、spec 贴图需与 OBJ 保持在同一目录。

4. 在 Blender 中用 **File → Import → Wavefront (.obj)** 导入 `c_hand_fit_skin.obj`，并打开对应原图作为参考图。模型导出时已按拟合相机变换放入归一化图像平面：前视图中原图宽高应设置为约 1 × 0.75 Blender 单位，图像中心与模型对齐。切换到前视图检查叠加结果；不要再对网格施加额外旋转、缩放或平移。
5. 将 Blender 叠加截图、输入尺寸、软件版本和误差表一并归档。若修改样例、关节映射、参数或迭代次数，应重新运行并保存新的报告，不覆盖原实验记录。


## 六、提交建议

可提交 C 的记录、映射表、拟合与对照脚本、样例输入、两阶段参数报告与误差 CSV、关键点投影对照图，以及经检查的拟合 OBJ、MTL 和贴图。不要提交 `NIMBLE_model/assets/`、`__pycache__/`、`output/rand_0_*` 或 Conda 临时目录。提交前检查 `git status --short`，逐项暂存；不要用 `git add .`。
