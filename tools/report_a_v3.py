"""Generate local results from completed V3 runs, without copying clinical images."""
import csv,json,sys
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont

root=Path(sys.argv[1])
labels=['OCTA-500 3M FAZ','CHASE_DB1','Duke DME','Ultrasound','Ultrasound']
methods=['区域生长与轮廓平滑','Frangi 与局部对比度','黑帽变换与视网膜约束','局部纹理与候选区筛选','增加置信度门槛']
def data(p):
    return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def load(p):
    return json.loads(p.read_text(encoding='utf8'))
rows=data(root/'summary.csv')+data(root/'gate_ablation/summary.csv')
assert [a['task'] for a in rows]==['octa500_faz','chase_db1','duke_dme','ultrasound','ultrasound']
base=[load(Path('outputs/A_FAZ_20261221_152405/adaptive_plus/summary.json'))['all']['metrics']['dice']['image_macro']]
for i in [7,11,9,9]:
    base.append(load(Path(f'results/member_a/A-EXP-{i:03}/summary.json'))['all']['metrics']['dice']['patient_macro'])
im=Image.new('RGB',(3000,1420),'white')
draw=ImageDraw.Draw(im)
def txt(x,y,s,size=44,b=False,r=False,color='#162634'):
    font=ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if b else '')+'.ttc',size)
    l,t,h,v=draw.textbbox((0,0),s,font=font)
    draw.text((x-(h if r else l),y-(v+t)/2),s,font=font,fill=color)
txt(80,107,'传统分割方法 V3  ·  四项任务测试结果',73,True)
txt(80,216,'对照列取上一轮各任务中最高的增强版 Dice。其余五列均为 V3 测试结果。',45)
txt(80,353,'数据集',46,True)
txt(620,353,'方法',46,True)
xs=[1460,1710,1970,2300,2580,2920]
for x,s in zip(xs,['对照 Dice','Dice ↑','IoU ↑','Precision ↑','Recall ↑','HD95 (px) ↓']):
    txt(x,353,s,43,True,True)
html="""<!doctype html><meta charset=utf-8><title>V3 案例对照</title>
<style>body{max-width:1200px;margin:3% auto;background:#101820;color:#eee;font:17px Microsoft YaHei}
img{width:100%;display:block;margin-top:12px}section{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}
h2{color:#75dad0;margin-top:55px}h3{font-weight:normal;margin-top:40px}</style>
<h1>传统分割 V3 · 测试样本</h1>每组按阳性图像 Dice 展示最低、中间和最高的样本，另列出阴性误检与阳性漏检示例。仅供本地使用。"""
for i,a in enumerate(rows):
    y=480+i*131
    draw.line((80,y-66,2920,y-66),fill='#ccd5db',width=3)
    txt(80,y,labels[i],46)
    txt(620,y,methods[i],44)
    for j,(x,v) in enumerate(zip(xs,[base[i]]+[float(a[k]) for k in ('dice','iou','precision','recall','hd95')])):
        txt(x,y,format(v,'.2f' if j==5 else '.4f'),48,j==1,True,'#007063' if j==1 else '#162634')
    task=a['task']
    d=(root if i<4 else root/'gate_ablation')/task
    src=Path('data/raw/octa500_faz' if i==0 else 'data/processed/'+task)
    manifest={z['sample_id']:z for z in data(src/'splits.csv') if z['split']=='test'}
    per=data(d/'per_sample.csv')
    assert len(per)==len(manifest)==int(a['n'])
    assert {z['sample_id'] for z in per}==set(manifest)
    pos=sorted([z for z in per if z['gt_positive']=='True'],key=lambda z:float(z['dice']))
    html+=f'<h2>{labels[i]} · {methods[i]}</h2>'
    examples=[('最低',pos[0]),('中间',pos[len(pos)//2]),('最高',pos[-1])]
    for case,title in [('pred_only','阴性误检'),('gt_only','阳性漏检')]:
        ex=next((z for z in per if z['empty_case']==case),None)
        if ex and ex!=pos[0]:examples.append((title,ex))
    for title,z in examples:
        sid=z['sample_id']
        html+=f'<h3>{title} · {sid} · Dice {float(z["dice"]):.4f}</h3><section>'
        for tag,path in [('原图',src/manifest[sid]['image_path']),('参考标注',src/manifest[sid]['mask_path']),('V3 预测',d/'predictions'/(sid+'.png'))]:
            assert path.exists()
            import os
            html+=f'<div>{tag}<img loading="lazy" src="{Path(os.path.relpath(path,root)).as_posix()}"></div>'
        html+='</section>'
draw.line((80,1070,2920,1070),fill='#ccd5db',width=3)
for j,a in enumerate(rows[-2:]):
    txt(80,1150+j*84,f"超声{'有' if j else '无'}门槛    阳性 Dice {float(a['gt_positive_dice']):.4f}     阴性误检 {a['neg_fp']}/488     阳性预测为空 {a['miss']}/325     HD95 有效 {a['valid_hd95']}/813",43)
txt(80,1335,'FAZ 按图像平均（40 张），其余按病例平均。HD95 仅统计预测与标注均非空的图像。',41,color='#425769')
im.save(root/'V3_metrics.png',dpi=(300,300))
(root/'examples.html').write_text(html,encoding='utf8')
with (root/'local_registry.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f)
    w.writerow(['local_id','task','method','reference_dice','delta_dice',*rows[0].keys(),'summary_path'])
    for i,a in enumerate(rows):
        w.writerow([f'A-V3-{i+1:02}',labels[i],methods[i],base[i],float(a['dice'])-base[i],*a.values(),('gate_ablation/' if i==4 else '')+a['task']+'/summary.json'])
