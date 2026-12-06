"""在仓库根目录设置 PYTHONPATH=src 后生成预实验错例图。

红框表示标注目标，青框表示检测框，黄线表示缓存骨架。
默认绘制开发组；--split test 绘制测试组已匹配目标的错例。
"""
import argparse
import csv,json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from export_reports import VALUES
parser=argparse.ArgumentParser(description="生成中文错例复核图")
parser.add_argument("--split", choices=("development", "test"), default="development")
parser.add_argument("--font", default="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
args=parser.parse_args()
font=ImageFont.truetype(args.font, 14)
from gesture_recognition.classification import _points,_distance,_angle,FINGERS
from gesture_recognition.experiment import iou
root=Path('data/processed/hagrid_pilot')
rows={r['image_id']:r for r in csv.DictReader((root/'split.csv').open()) if r['split']==args.split}
cache=json.loads((root/'landmarks.json').read_text())
fail=list(csv.DictReader((root/f'{args.split}_results/failure_review.csv').open()))
ids=list(dict.fromkeys(r['image_id'] for r in fail if args.split=='development' or r['outcome']!='missed'))
out=root/f'{args.split}_review';out.mkdir(exist_ok=True)
for start in range(0,len(ids),6):
    sheet=Image.new('RGB',(1200,900),'white');draw=ImageDraw.Draw(sheet)
    for j,id in enumerate(ids[start:start+6]):
        row=rows[id]; entry=cache[id]; box=[float(row[k]) for k in ('x1','y1','x2','y2')]
        im=Image.open(Path('data/raw/hagrid_pilot')/row['image_path']).convert('RGB'); d=ImageDraw.Draw(im)
        d.rectangle(box,outline='red',width=2)
        for hand in entry['hands']:
            d.rectangle(hand['bbox'],outline='cyan',width=2)
            for a,b in [(0,5),(0,17),(5,9),(9,13),(13,17)]+[(a,b) for finger in FINGERS for a,b in zip(finger,finger[1:])]:
                pa,pb=hand['landmarks'][a],hand['landmarks'][b]
                d.line((pa['x']*im.width,pa['y']*im.height,pb['x']*im.width,pb['y']*im.height),fill='yellow',width=2)
        x=(j%3)*400;y=(j//3)*450
        im.thumbnail((390,360));sheet.paste(im,(x,y+55))
        outcomes=' '.join(VALUES[r['method']]+':'+VALUES[r['prediction']] for r in fail if r['image_id']==id)
        draw.text((x+5,y+5),f'{start+j+1}. {id[:8]} 真实={VALUES[row["label"]]}',fill='black',font=font)
        draw.text((x+5,y+23),outcomes,fill='black',font=font)
        hand=max(entry['hands'],key=lambda h:iou(box,h['bbox']),default=None)
        if hand and iou(box,hand['bbox'])>=.1:
            p=_points(hand['landmarks'],entry['width'],entry['height']);scale=_distance(p[0],p[9])
            delta=[round((_distance(p[t],p[0])-_distance(p[pi],p[0]))/scale,3) for m,pi,di,t in FINGERS]
            angles=[tuple(round(_angle(p[a],p[b],p[c]),1) for a,b,c in ((m,pi,di),(pi,di,t))) for m,pi,di,t in FINGERS]
            print(id,VALUES[row['label']],'径向差',delta,'夹角',angles)
    path=out/f'failures_{start//6+1}.jpg';sheet.save(path)
    print(path)
