# 数据与文件约定

成员 B 使用 HaGRID 的张开手掌（palm）、握拳（fist）、单伸食指（one）和剪刀手（peace）图像及对应标注。报告记录的 400 张预实验数据没有提交到 Git 仓库。新克隆者可在仓库根目录运行 `python scripts/download_assets.py --assets hagrid` 下载数据源并按固定种子、每类样本数准备实验数据；该源压缩包约 1.01 GB。

- `raw/`：原始图像与源标注，保留原编号，不覆盖原文件。
- `processed/manifest.csv`：目标图像编号、路径、参与者编号、真实类别与目标框。
- `processed/split.csv`：清单及参与者互不重叠的开发组、测试组分配。
- `processed/landmarks.json`：图像尺寸、镜像状态与缓存检测结果。
- `processed/*_results/`：逐图预测、数量及正确率汇总、待复核错例表和参数。
- `processed/hagrid_pilot/reports/`：中文汇报表，包含结果汇总、逐图预测、分组清单及已注释错例。

预期目录为 `raw/hagrid_pilot/` 和 `processed/hagrid_pilot/`。详见[成员 B 实验报告与复现说明](../docs/member_b.md)。报告与说明使用中文，程序字段和类别代码保持稳定。数据源许可为 CC-BY-SA-4.0，使用或再分发时应保留来源及许可。不得编造参与者编号；应随实验报告保留清单与缓存副本。
