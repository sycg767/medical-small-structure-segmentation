"""Run member A V3 with fixed grids, held-out testing and local records."""
import csv, json, platform, sys, time, itertools, statistics, traceback
from pathlib import Path
from collections import defaultdict
import numpy as np
import cv2, scipy, PIL
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from models.member_a_v3 import load_model,prepare,segment,nerve
from shared.dataset import FrozenDataset,sha256,read_manifest,release_pins
from shared.metrics import evaluate,METRICS
from shared.aggregate import summarize
from scripts.evaluate import evaluate_directory
from tools.run_a_faz import DATA,read,save,table

FAZ='octa500_faz'
US='ultrasound'
GRIDS={
 FAZ:dict(ratio=[.38,.48,.58,.68,.78,.88],smooth=[1.5,2.5,3.5,5]),
 'chase_db1':dict(mix=[.35,.6,.85,1.],threshold=[.09,.14,.19,.24,.29,.34]),
 'duke_dme':dict(contrast=[.08,.14,.20,.28,.36],ceiling=[.38,.48,.58,.68,.78]),
 US:dict(penalty=[.15,.35,.7],radius=[10,13,16])}
OUT=ROOT/'outputs'/time.strftime('A_V3_%Y%m%d_%H%M%S')
def samples(task,split):
    if task==FAZ:
        with (DATA/'splits.csv').open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                if r['split']==split:
                    yield *read(r),dict(r,patient_id=r['sample_id'])
    else:
        yield from FrozenDataset(task,split)

def macro(rows):
    groups=defaultdict(list)
    for pid,d in rows:
        groups[pid].append(d)
    return statistics.mean(statistics.mean(v) for v in groups.values())

def select(task,d):
    grid=GRIDS[task]
    configs=[dict(zip(grid,v)) for v in itertools.product(*grid.values())]
    results=[[] for _ in configs]
    for image,gt,r in samples(task,'val'):
        features=prepare(task,image)
        positive=bool(gt.any())
        for c,store in zip(configs,results):
            if task==US:
                p,confidence=nerve(features,**c)
            else:
                p,confidence=segment(task,features,c),1.
            denom=int(gt.sum())+int(p.sum())
            dice=2*int((p&gt).sum())/denom if denom else 1.
            store.append((r['patient_id'],positive,dice,confidence))
    scores=[]
    for c,records in zip(configs,results):
        gates=[-100.]
        if task==US:
            gates.extend(np.quantile([z[-1] for z in records],[.1,.2,.3,.4,.5,.6,.7,.8]).tolist())
        for gate in gates:
            total=macro((pid,v if s>=gate else float(not pos)) for pid,pos,v,s in records)
            gt=macro((pid,v if s>=gate else 0.) for pid,pos,v,s in records if pos)
            config=dict(c,gate=gate) if task==US else c
            scores.append(dict(settings=config,all_dice=total,positive_dice=gt,
                neg_fp=sum(not pos and s>=gate for _,pos,_,s in records) if task==US else None))
    save(d/'validation.json',scores)
    if task==US:
        floor=.8*max(s['positive_dice'] for s in scores)
        return max((s for s in scores if s['positive_dice']>=floor),
                   key=lambda s:.75*s['positive_dice']+.25*s['all_dice'])
    return max(scores,key=lambda s:s['all_dice'])

def run(task):
    start=time.perf_counter()
    d=OUT/task
    pred=d/'predictions'
    pred.mkdir(parents=True)
    if task!=FAZ:
        read_manifest(FrozenDataset(task,'val').root,task,pins=release_pins(task))
    best=select(task,d)
    config=dict(task_id=task,model_id='member_a_v3',spec_version='1.3',checkpoint_path=None,
                checkpoint_sha256=None,**best)
    save(d/'config.json',config)
    log(task,'frozen',best)
    model=load_model(task_id=task,device='cpu',config_path=d/'config.json')
    for image,_,r in samples(task,'test'):
        p=model.predict(image)
        Image.fromarray(p*255).save(pred/(r['sample_id']+'.png'))
    log(task,'predictions',len(list(pred.glob('*.png'))))
    if task!=FAZ:
        rows,summary=evaluate_directory(task,'test',pred,model='member_a_v3',prompt_mode='none')
        table(d/'patient.csv',[dict(patient_id=pid,**{m:info['image_macro'] for m,info in
            summarize([r for r in rows if r['patient_id']==pid])['all']['metrics'].items()})
            for pid in sorted({r['patient_id'] for r in rows})])
    else:
        rows=[]
        for _,gt,r in samples(task,'test'):
            sid=r['sample_id']
            with Image.open(pred/(sid+'.png')) as im:
                rows.append(dict(sample_id=sid,status='ok',**evaluate(np.array(im)//255,gt)))
        assert len(rows)==40
        summary=summarize([dict(r,patient_id=r['sample_id']) for r in rows],
                          expected_sample_ids={p.stem for p in pred.glob('*.png')})
        for key in ['all','gt_positive']:
            summary[key].pop('n_patients')
            for m in summary[key]['metrics'].values():
                m.pop('patient_macro')
                m.pop('n_valid_patients')
        summary.update(task_id=task,model_id='member_a_v3',dataset_version='local_3M_2D',
                       splits_sha256=sha256(DATA/'splits.csv'),prompt_mode='none',split='test')
    save(d/'summary.json',summary)
    table(d/'per_sample.csv',rows)
    key='image_macro' if task==FAZ else 'patient_macro'
    a=summary['all']
    line=dict(task=task,aggregation=key,n=len(rows),**{m:a['metrics'][m][key] for m in METRICS},
              gt_positive_dice=summary['gt_positive']['metrics']['dice'][key],
              neg_fp=a['n_negative_false_positives'],miss=a['n_complete_misses'],
              valid_hd95=a['metrics']['hd95']['n_valid_images'],
              worst_positive=min((r for r in rows if r['gt_positive']),key=lambda r:r['dice'])['sample_id'],
              seconds=time.perf_counter()-start)
    log(line)
    return line

def log(*args):
    print(*args,flush=True)
    with (OUT/'run.log').open('a',encoding='utf8') as f:
        print(*args,file=f)

if __name__=='__main__':
    cv2.setNumThreads(1)
    OUT.mkdir(parents=True)
    log(OUT)
    save(OUT/'run_meta.json',dict(command=sys.argv,python=sys.executable,platform=platform.platform(),
      python_version=sys.version,versions=[np.__version__,scipy.__version__,PIL.__version__,cv2.__version__],
      code_commit_sha='PRE_GIT',device='cpu',seed=0,weights=None,prompt='none',evaluation_version='1.3',
      archive_sha256=sha256(DATA.parent/'OCTA-500_3M_FAZ_2D_local.zip'),
      source_sha256={f:sha256(ROOT/f) for f in ['tools/run_a_v3.py','models/member_a_v3.py','tools/run_a_faz.py',
      'shared/dataset.py','scripts/evaluate.py','shared/metrics.py','shared/aggregate.py']}))
    report=[]
    for task in sys.argv[1:] or GRIDS:
        try:
            report.append(run(task))
            table(OUT/'summary.csv',report)
        except Exception:
            log(task,traceback.format_exc())
    if len(report)!=len(sys.argv[1:] or GRIDS):
        raise SystemExit(1)
