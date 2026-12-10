# 数据与文件约定

成员 B 使用 HaGRID 的张开手掌（palm）、握拳（fist）、单伸食指（one）和剪刀手（peace）图像及对应标注。本地已准备来自 cj-mills 30k/384p 镜像的 400 张预实验图像，位于 `raw/hagrid_pilot/`；来源记录与按参与者划分的清单位于 `processed/hagrid_pilot/`。

- `raw/`：原始图像与源标注，保留原编号，不覆盖原文件。
- `processed/manifest.csv`：目标图像编号、路径、参与者编号、真实类别与目标框。
- `processed/split.csv`：清单及参与者互不重叠的开发组、测试组分配。
- `processed/landmarks.json`：图像尺寸、镜像状态与缓存检测结果。
- `processed/*_results/`：逐图预测、数量及正确率汇总、待复核错例表和参数。
- `processed/hagrid_pilot/reports/`：中文汇报表，包含结果汇总、逐图预测、分组清单及已注释错例。

本次预实验的清单与缓存均在 `processed/hagrid_pilot/` 下。详见[成员 B 实验报告与复现说明](../docs/member_b.md)。报告与说明使用中文，程序字段和类别代码保持稳定。具体数据文件由 Git 忽略，大型数据需单独共享。不得编造参与者编号；应随实验报告保留清单与缓存副本。
