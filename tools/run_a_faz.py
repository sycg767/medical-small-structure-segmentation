"""Local A extension. Run python tools/run_a_faz.py from the repository root."""
import csv, hashlib, json, platform, sys, time
from pathlib import Path
import numpy as np
import scipy
from scipy import ndimage as nd
import PIL
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shared.contracts import Prompt, validate_image
from shared.metrics import evaluate, METRICS
from shared.aggregate import summarize
from models.traditional import otsu_threshold, adaptive_threshold, _clahe

DATA = ROOT/'data/raw/octa500_faz'
OUT = ROOT/'outputs'/('A_FAZ_'+time.strftime('%Y%m%d_%H%M%S'))

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save(p, obj):
    p.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf8')

def table(p, rows):
    with p.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def central_component(mask):
    mask = nd.binary_opening(mask, iterations=2)
    labels, n = nd.label(mask)
    if not n:
        return mask
    y,x = np.ogrid[:mask.shape[0],:mask.shape[1]]
    weights = np.exp(-((y-151.5)**2+(x-151.5)**2)/(2*23**2))
    scores = np.bincount(labels.ravel(), weights.ravel())[1:]
    selected = labels == (1+scores.argmax())
    return nd.binary_fill_holes(nd.binary_closing(selected, iterations=3))

class Faz:
    def __init__(self, config):
        self.c = config

    def predict(self, image, prompt: Prompt | None = None):
        validate_image(image)
        if prompt is not None or image.shape[:2] != (304,304):
            raise ValueError('Expected unprompted 304x304 FAZ input')
        c = self.c
        gray = np.asarray(Image.fromarray(image).convert('L'))
        if c.get('clahe'):
            gray = _clahe(gray, 2., 4, 4)
        if c.get('sigma'):
            gray = nd.gaussian_filter(gray.astype('f'), c['sigma']).round().astype('uint8')
        inverted = 255-gray
        if c['method']=='otsu':
            mask = otsu_threshold(inverted)
        else:
            mask = adaptive_threshold(inverted, {'threshold':dict(method='adaptive_mean',
                block_size=c['block'], c=-c['offset'])})
        if c['enhanced']:
            mask = central_component(mask)
        return mask.astype('uint8')

def load_model(*, task_id, device, checkpoint_path=None, config_path=None):
    if task_id!='octa500_faz' or device!='cpu' or checkpoint_path is not None:
        raise ValueError('Local CPU FAZ only')
    return Faz(json.loads(Path(config_path).read_text()))

def read(r):
    with Image.open(DATA/r['image_path']) as im:
        x = np.array(im.convert('RGB'))
    with Image.open(DATA/r['mask_path']) as im:
        y = np.array(im)//255
    return x,y

def main():
    start = time.perf_counter()
    OUT.mkdir(parents=True)
    rows = list(csv.DictReader((DATA/'splits.csv').open(encoding='utf-8-sig')))
    assert len(rows)==len({r['sample_id'] for r in rows})==200
    assert [sum(r['split']==s for r in rows) for s in ('train','val','test')]==[140,20,40]
    hashes = {r['sample_id']:sha(DATA/r['image_path']) for r in rows}
    groups = {}
    for r in rows:
        x,y = read(r)
        key = hashlib.sha256(x.tobytes()).hexdigest()
        groups.setdefault(key,[]).append([r['sample_id'],r['split'],hashes[r['sample_id']],hashlib.sha256(y.tobytes()).hexdigest()])
    duplicates = [v for v in groups.values() if len(v)>1]
    save(OUT/'duplicates.json',duplicates)
    assert all(a[1]=='train' for group in duplicates for a in group), 'Review cross-split duplicates' 
    meta = dict(task_id='octa500_faz',dataset_version='local_3M_2D',splits_sha256=sha(DATA/'splits.csv'),
        archive_sha256=sha(DATA.parent/'OCTA-500_3M_FAZ_2D_local.zip'),device='cpu',seed=0,
        code_commit_sha='PRE_GIT', command='python tools/run_a_faz.py', evaluation_version='1.3',
        prompt_mode='none',checkpoint_sha256=None,system=platform.platform(),python=sys.version,
        versions=[np.__version__, scipy.__version__, PIL.__version__],
        aggregation='Image macro only. Sample IDs are grouping keys, no patient identifiers supplied.',
        source_sha256={f:sha(ROOT/f) for f in ['tools/run_a_faz.py','models/traditional.py',
        'shared/metrics.py','shared/aggregate.py','shared/contracts.py']})
    save(OUT/'run_meta.json',meta)
    val = [read(r) for r in rows if r['split']=='val']
    test = [r for r in rows if r['split']=='test']
    grids = {
        'otsu':[dict(method='otsu',enhanced=False)],
        'adaptive':[dict(method='adaptive',enhanced=False,block=b,offset=k)
                    for b in [61,121,201] for k in [10,25,40,55]],
        'otsu_plus':[dict(method='otsu',enhanced=True,sigma=s) for s in [1,2,3,4,6]],
        'adaptive_plus':[dict(method='adaptive',enhanced=True,sigma=s,clahe=True,block=b,offset=k)
                         for s in [2,4] for b in [121,201] for k in [15,25,35,45]]}
    for name,grid in grids.items():
        d = OUT/name
        d.mkdir()
        scores = []
        for c in grid:
            model = Faz(c)
            ds = []
            for x,y in val:
                p = model.predict(x)
                ds.append(2*int((p&y).sum())/(int(p.sum())+int(y.sum())))
            scores.append(dict(config=c,val_dice=float(np.mean(ds))))
        save(d/'validation.json',scores)
        best = max(scores,key=lambda z:z['val_dice'])
        save(d/'config.json',best['config'])
        print(name,best,flush=True)
    report = []
    for name in grids:
        d = OUT/name
        t = time.perf_counter()
        model = load_model(task_id='octa500_faz',device='cpu',config_path=d/'config.json')
        pred = d/'predictions'
        pred.mkdir()
        records = []
        for r in test:
            sid = r['sample_id']
            x,y = read(r)
            path = pred/(sid+'.png')
            Image.fromarray(model.predict(x)*255).save(path)
            with Image.open(path) as im:
                metrics = evaluate(np.array(im)//255,y)
            records.append(dict(sample_id=sid,status='ok',**metrics))
        table(d/'per_image.csv',records)
        stats = summarize([dict(a,patient_id=a['sample_id']) for a in records],
                          expected_sample_ids={r['sample_id'] for r in test})
        for group in ['all','gt_positive']:
            stats[group].pop('n_patients')
            for m in stats[group]['metrics'].values():
                m.pop('patient_macro')
                m.pop('n_valid_patients')
        save(d/'summary.json',dict(model_id=name,split='test',seconds=time.perf_counter()-t,**meta,**stats))
        m = stats['all']['metrics']
        line = dict(model=name,**{k:m[k]['image_macro'] for k in METRICS},
                    valid_hd95=m['hd95']['n_valid_images'],worst=min(records,key=lambda a:a['dice'])['sample_id'])
        print(line,flush=True)
        report.append(line)
    table(OUT/'summary.csv',report)
    print(OUT,time.perf_counter()-start)

if __name__=='__main__':
    main()
