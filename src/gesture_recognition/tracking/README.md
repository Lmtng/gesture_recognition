# zqq 摄像头与双手关键点

本目录归zqq 维护。camera.py 读取摄像头、检测最多两只手、保存照片与关键点，并调用成员 B 的可选分类函数。drawing.py 沿用 HandNIMBLE 的彩色骨架绘制。redraw.py 根据导出的文件重画关键点，供 zqq、B、C 核对坐标。

## Windows PowerShell 运行

在仓库根目录运行，先按根目录的环境说明安装依赖并激活环境。以下命令中的 python 应指向已安装 OpenCV 和 MediaPipe 的项目环境。当前模块已在 Python 3.11、MediaPipe 0.10.32、OpenCV 4.11 下验证离线流程；根目录配置的 Python 3.10、MediaPipe 0.10.21 组合仍需核验。

```powershell
$env:PYTHONPATH = (Join-Path (Get-Location) 'src')
python -m gesture_recognition.tracking.camera
```

将官方 Hand Landmarker 模型放在仓库的 models/hand_landmarker.task，该文件受 Git 忽略。也可用 --model 指定模型文件的位置。

窗口默认 960×540，可拖动缩放。按 S 保存一帧，按 R 开始或结束带骨架录像，按 Q 或 Esc 退出。录像用固定 20 FPS 编码，播放速度可能与现场不同，不能用它测实际运行帧率。保存后的终端会打印文件路径，生成内容位于 data/processed/zqq/。

先只举本人左手，再只举右手，核对标签。如果两边都相反，退出后加 --swap-handedness 再运行。JSON 同时记录原始标签与是否交换。--no-mirror 可关闭镜像，改变镜像设置后重新核对标签。

```powershell
python -m gesture_recognition.tracking.camera --swap-handedness
```

## 关键点交接

每次按 S 保存同名 PNG 与 JSON。PNG 是无骨架的原图，JSON 中的坐标直接对应这张图。width、height 是图像宽高，mirrored 表示是否镜像，hands 为逐只手的列表，无手时为空。

每只手记录 handedness、raw_handedness、handedness_score 和 landmarks。landmarks 包含编号 id 为 0 至 20 的字典，每个字典有 x、y、z。x、y 按图像宽高归一化，像素位置为 x×width、y×height。z 是相对深度估计，不作为实际厘米距离。hand_index 是当前帧检测顺序，不保证跨帧为同一个人或同一只手。

复画时将下面的 JSON 路径替换成刚保存的文件。程序输出同目录下的 *_redraw.png，用照片查看器打开，检查腕点与指尖是否对准。

```powershell
python -m gesture_recognition.tracking.redraw '.\data\processed\zqq\实际文件名.json'
```

## 成员 B 的函数接口

分类器接口已由成员 B 实现。摄像头程序对每只手调用 `classify_gesture(points, width, height)`；`points` 是含 `id`、`x`、`y`、`z` 的 21 个字典，返回 `palm`、`fist`、`one`、`peace` 或 `unknown`。

启用实时分类时使用已合并的函数路径：

```powershell
python -m gesture_recognition.tracking.camera --classifier gesture_recognition.classification:classify_gesture
```

未传 `--classifier` 时画面仅显示手侧和关键点。启用分类器后，每只手的 JSON 记录增加 `gesture` 字段，窗口与导出使用同一分类结果。未启用分类器时不包含该字段。接口、保存重算与构造双手联调检查已通过；实际摄像头仍需模型和可用设备。详见 `docs/member_b.md` 的联调记录。

## 场景验收记录

在下表逐项填入实际结果和样例文件名。待实测的项目保留为待测。

| 场景 | 核对内容 | 结果 | 证据文件 |
| --- | --- | --- | --- |
| 无手 | 显示 0，导出的 hands 为空 | 待测 | |
| 本人左手 | 标签、腕点及五个指尖 | 待测 | |
| 本人右手 | 标签、腕点及五个指尖 | 待测 | |
| 双手同时出现 | 两组关键点分别对应本手 | 待测 | |
| 双手做不同手势 | B 接入后结果贴对手 | 待测 | |
| 双手移出画面 | 旧标签消失 | 待测 | |
| JSON 复画 | 与同名原图的位置一致 | 待测 | |

## 2026 年 12 月 5 日手指交叉检查

对同名原图和 JSON 复画结果做了人工对照，下面是三张图片的观察结果。文件保存在本地 data/processed/zqq/，数据受 Git 忽略。这组检查尚无逐点人工标注，未计算关键点精度。

| 样本编号 | 原图与复画对照 |
| --- | --- |
| 20261205_235731_352442 | 五指分开，中指和无名指的骨架基本贴合可见手指。 |
| 20261205_235734_821118 | 中指与无名指明显重叠，两组指尖预测挤在一起，隐藏指节无法从图片独立核实。 |
| 20261205_235741_897332 | 原图呈交叉姿态，复画的中指与无名指骨架近乎竖直，未还原交叉。 |

中指点编号为 9—12，无名指为 13—16。绘制代码沿各指固定编号连接；第三张的交叉偏差已经存在于模型输出坐标。后续可在同一姿态下改变手掌角度、改善手部曝光，再保存图片对照。当前三张图不足以评价全部交叉姿态的成功率。

## Git 提交

本模块代码已合并到集成分支。后续修改请从团队当前集成分支创建新的功能分支，并在提交前检查实际摄像头验收记录。

```powershell
git status
git add src/gesture_recognition/tracking
git commit -m "完善摄像头跟踪与关键点导出"
git push -u origin feature/zqq
```

推送后在 GitHub 发起该分支到 main 的 Pull Request，邀请组员检查。数据与模型按仓库现有规则留在本地。




## 离线分类联调

```powershell
python -m unittest discover -s tests -v
python scripts/verify_tracking_pipeline.py
```

该脚本用已保存图像测试真实检测模型、逐手分类、骨架绘制和 JSON 导出，不调用摄像头。不会替代上表的实机验收。检测模型下载后，已在本项目固定的 MediaPipe 0.10.21、OpenCV 4.10.0 和本地 Python 3.12 环境中验证；Python 3.10 环境仍需独立验证。
