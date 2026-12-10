"""导出中文实验表格，保留原始机器字段文件及冻结记录。"""
import csv
from pathlib import Path

ROOT = Path('data/processed/hagrid_pilot')
HEADERS = {'image_id':'图像编号','image_path':'图像路径','participant_id':'参与者编号','split':'数据组',
           'label':'真实类别','method':'方法','prediction':'预测类别','outcome':'结果','target_iou':'目标交并比',
           'explanation':'原因说明','failure_category':'失败类型','total':'总数','correct':'认对',
           'wrong':'错分','unknown':'待判定','missed':'漏检','accuracy':'正确率',
           'x1':'左上角横坐标','y1':'左上角纵坐标','x2':'右下角横坐标','y2':'右下角纵坐标'}
VALUES = {'palm':'张开手掌','fist':'握拳','one':'单伸食指','peace':'剪刀手','unknown':'待判定','missed':'漏检',
          'position':'位置法','angle':'夹角法','correct':'认对','wrong':'错分','all':'总体',
          'development':'开发组','test':'测试组','no_detection':'未检测到手','non_target_only':'仅检测到非目标手',
          'position_ambiguity':'位置状态不确定','angle_ambiguity':'夹角状态不确定',
          'landmark_error':'关键点误差','projected_geometry':'投影几何问题'}
NOTES = {
'd2a86b46':'未检测到任何手。目标手掌较小，室外背景光较强；这些仅为可能影响因素，未证实具体原因。',
'6098b8c6':'仅检测到放下的非目标手，目标交并比为 0。举起的拳头较小，匹配规则正确排除了另一只手。',
'629e3e52':'未检测到任何手。举起的拳头位于明亮窗户前，目标对比度不足可能造成影响。',
'ec4cff6d':'未检测到任何手。目标拳头在全身图像中占比较小。',
'018f74c8':'目标匹配正确。小指的投影径向差为 -0.026，位于位置法不确定区间 [-0.05, 0.15]。夹角法正确判为握拳。',
'e8380fc7':'仅检测到放下的非目标手，目标交并比为 0。举起的食指目标较小；匹配规则正确排除了非目标手。',
'b8ab1c04':'目标匹配正确。无名指 PIP/DIP 角为 128.8°/126.6°，位于弯曲与伸展阈值之间。位置法正确判为单伸食指。',
'7db97fbd':'虽可见举起的食指，但未检测到任何手。可确认检测失败，不能仅凭该图像确定具体原因。',
'eeb0294a':'目标匹配正确，原图局部支持单伸食指标签。缓存中指也呈伸展状态，径向差为 0.511，夹角为 179.7°/177.4°，导致两种方法均判为剪刀手。疑似小目标关键点定位误差，保留原标签。',
'aa73e700':'未检测到任何手。举起的目标在全身图像中较小，空间细节不足可能造成影响。',
'70ac94e8':'目标匹配正确。中指径向差 -0.029 位于位置法不确定区间。夹角法正确判为单伸食指。',
'c156d099':'未检测到任何手。图像清晰度、对比度较低且目标较小，可能影响检测。',
'2d16189f':'未检测到任何手。目标较小，窗户造成较强逆光，可能影响检测。',
'fe373f3a':'未检测到任何手。远距离全身图像中的目标很小，且对比度较低。',
'1e66a175':'目标匹配正确。无名指 PIP 角 123.3° 处于不确定区间；小指虽在图像中弯曲，投影角 168.0°/176.7° 却接近伸直。体现二维投影或关键点局限，位置法正确判为剪刀手。',
'eca4da00':'虽可见剪刀手，但未检测到任何手。具体原因不确定，背景光照与有限细节可能造成影响。',
'7f5da8c2':'目标匹配正确。缓存食指接近伸直，夹角 179.1°/175.4°，径向差 0.175，因此将握拳判为单伸食指。全图叠加结果提示关键点误差，但目标较小，结论存在不确定性。',
'7a58dc59':'目标匹配正确。无名指与小指夹角落入不确定区间，分别为 133.0°/147.4° 和 141.6°/132.8°。位置法正确判为单伸食指。',
'97397e9a':'目标匹配正确。小指 PIP/DIP 角 123.4°/148.5° 位于不确定区间。位置法正确判为单伸食指。',
'a7ea6a22':'匹配到正确目标区域，但缓存食指呈弯曲状态，PIP 角为 65.6°、径向差为 -0.184，与可见剪刀手不一致。两种方法均拒绝该非目标手指组合，疑似关键点或投影误差。',
'c547f1ad':'目标匹配正确。小指径向差 0.173 呈伸展状态，而其 PIP 角 151.2° 不明确。位置法拒绝非目标组合，夹角法拒绝不确定几何。弯曲手指的投影或定位误差可能造成影响。',
'4e3a59af':'匹配到正确目标区域。缓存中四指均呈伸展状态，导致将剪刀手判为张开手掌。目标非常小，全图叠加不足以确认准确解剖位置；疑似关键点误差，保留源标签。',
}


def translate_note(row):
    if not row.get('explanation'):
        return ''
    prefix = row['image_id'][:8]
    if prefix in NOTES:
        return NOTES[prefix]
    note = row['explanation']
    if note.startswith('No hand detections'):
        return '整帧推理缓存中没有手部检测结果。已根据缓存确认；未逐张目视复核具体图像原因。'
    if note.startswith('Hands were detected'):
        return '检测到了手，但均未达到目标匹配阈值（IoU < 0.1）。已根据缓存确认目标检测或匹配失败；未逐张目视复核具体图像原因。'
    if any('\u4e00' <= char <= '\u9fff' for char in note):
        return note
    raise ValueError('存在尚未翻译的错例：' + row['image_id'])


def export(source, destination):
    with source.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        fields, rows = reader.fieldnames, list(reader)
    with destination.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=[HEADERS[f] for f in fields])
        writer.writeheader()
        for row in rows:
            translated = {}
            for key, value in row.items():
                if key == 'explanation':
                    value = translate_note(row)
                elif key in ('label','method','prediction','outcome','split','failure_category'):
                    value = VALUES[value]
                translated[HEADERS[key]] = value
            writer.writerow(translated)
    return len(rows)


def main():
    out = ROOT / 'reports'
    out.mkdir(exist_ok=True)
    sources = {'分组清单.csv':ROOT/'split.csv'}
    for split, title in [('development','开发组'),('test','测试组')]:
        for name, suffix in [('summary','结果汇总'),('predictions','逐图预测')]:
            sources[f'{title}_{suffix}.csv'] = ROOT/f'{split}_results/{name}.csv'
        sources[f'{title}_错例分析.csv'] = ROOT/f'{split}_review/annotated_failures.csv'
    for name, source in sources.items():
        print(f'{name}：{export(source, out/name)} 条记录')


if __name__ == '__main__':
    main()
