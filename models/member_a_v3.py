"""Member A, classical V3 extensions. No changes to shared model/task IDs."""
import json
from pathlib import Path
import cv2 as cv
import numpy as np
from scipy import ndimage as nd
from shared.contracts import Prompt, validate_image, validate_mask

def blur(x, s):
    return cv.GaussianBlur(x, (0, 0), s)

def disk(r):
    return cv.getStructuringElement(cv.MORPH_ELLIPSE, (2*r+1, 2*r+1))

def components(m, minimum):
    n, labels, stats, _ = cv.connectedComponentsWithStats(m.astype('uint8'))
    return (labels > 0) & (stats[:,4][labels] >= minimum)

def faz(x, ratio, smooth):
    # Seed at the darkest broad depression near the scan centre.
    y,u = np.indices(x.shape)
    dist = ((y-151.5)**2 + (u-151.5)**2)
    seed = np.unravel_index(np.argmin(blur(x, 7) + .024*dist), x.shape)
    lo = blur(x, 6)[seed]
    bg = np.median(x)
    limit = lo + ratio*(bg-lo)
    field = blur(x, smooth)
    valid = (field < limit) & (dist < 92**2)
    # Grow from a small seed only through connected low-intensity pixels.
    start = ((y-seed[0])**2+(u-seed[1])**2 < 6**2) & valid
    region = nd.binary_propagation(start, mask=valid)
    filled = nd.binary_fill_holes(cv.morphologyEx(region.astype('uint8'),cv.MORPH_CLOSE,disk(3)))
    return blur(filled.astype('f'), 2.5) > .5

def vessel_features(rgb):
    green = rgb[:,:,1].copy()
    fov = nd.binary_fill_holes(blur(rgb[:,:,0].copy(),4)>25).astype('uint8')
    fov = cv.erode(fov,disk(12)).astype(bool)
    if not fov.any():
        empty = np.zeros(green.shape, dtype=np.float32)
        return empty, empty.copy(), fov
    a = cv.createCLAHE(clipLimit=2.0,tileGridSize=(10,10)).apply(green).astype('f')
    a = blur(a,1)
    vessel = np.zeros_like(a)
    for s in [1.4,2.5,4.,6.]:
        z = blur(a,s)
        def deriv(i,j):
            return cv.Sobel(z,cv.CV_32F,i,j,ksize=3)*(.25*s*s)
        xx,xy,yy = deriv(2,0),deriv(1,1),deriv(0,2)
        diff = np.hypot(xx-yy,2*xy)
        hi,lo = (xx+yy+diff)/2,(xx+yy-diff)/2
        # Dark ridges require positive dominant curvature.
        strength = hi**2 + lo**2
        c = max(float(np.percentile(strength[fov],99)),1.)
        response = np.exp(-2*lo**2/(hi**2+1e-5)) * (1-np.exp(-strength/c))
        vessel = np.maximum(vessel,np.where(hi>abs(lo),response,0))
    contrast = np.maximum(blur(a,9)-a,0)
    contrast /= max(float(np.percentile(contrast[fov],99)),1.)
    return vessel,contrast,fov

def chase(features, mix, threshold):
    v,b,fov = features
    raw = (mix*v+(1-mix)*b > threshold) & fov
    return components(cv.morphologyEx(raw.astype('uint8'),cv.MORPH_CLOSE,disk(1)),70)

def fluid_features(x):
    # Detect hyporeflective pockets bounded above and below by retinal tissue.
    x = x.copy()
    x[x==255] = 0
    a = blur(x,2)
    peak = np.percentile(a,98)
    a /= max(peak,1)
    h,w = a.shape
    y,u = np.indices(a.shape)
    band = (y>.11*h)&(y<.78*h)&(u>.08*w)&(u<.92*w)
    tissue = (blur(a,3)>.52)&band
    top = nd.median_filter(np.argmax(tissue,axis=0),size=31)
    bottom = h-1-nd.median_filter(np.argmax(tissue[::-1],axis=0),size=31)
    band &= (y>top+3)&(y<bottom-4)&tissue.any(axis=0)
    blackhat = cv.morphologyEx(a,cv.MORPH_BLACKHAT,np.ones((65,29),np.uint8))
    axial = np.minimum(np.maximum.accumulate(a,axis=0),
                       np.maximum.accumulate(a[::-1],axis=0)[::-1])-a
    return np.minimum(blackhat,axial)*band,a

def duke(features, contrast, ceiling):
    response,a = features
    m = ((response>contrast)&(a<ceiling)).astype('uint8')
    m = cv.morphologyEx(m,cv.MORPH_OPEN,disk(2))
    return components(cv.morphologyEx(m,cv.MORPH_CLOSE,disk(3)),120)

def nerve_features(x):
    a = cv.resize(x,(145,105),interpolation=cv.INTER_AREA)
    a = (a-a.mean())/max(float(a.std()),1.)
    mu = cv.blur(a,(7,7))
    texture = np.sqrt(np.maximum(cv.blur(a*a,(7,7))-mu*mu,0))
    y,u = np.indices(a.shape)
    # Approximate location and physical extent from training examples only.
    prior = ((u-85)/22)**2+((y-39)/18)**2
    signal = cv.blur(.65*mu+.55*texture-.35*cv.blur(a,(35,35)),(17,21))
    return signal,prior,mu

def nerve(features, penalty, radius):
    signal,prior,mu = features
    cy,cx = np.unravel_index(np.argmax(signal-penalty*prior),signal.shape)
    y,u = np.indices(mu.shape)
    m = (((u-cx)/radius)**2 + ((y-cy)/(radius*1.24))**2 < 1)&(mu>-.85)
    m = cv.morphologyEx(m.astype('uint8'),cv.MORPH_CLOSE,disk(2))
    return cv.resize(m,(580,420),interpolation=cv.INTER_NEAREST),float(signal[cy,cx])

def prepare(task,image):
    validate_image(image)
    if task=='chase_db1':
        return vessel_features(image)
    x = image[:,:,1].astype('f')
    return {'duke_dme':fluid_features,'ultrasound':nerve_features,'octa500_faz':lambda x:x}[task](x)

def segment(task,features,c):
    if task=='ultrasound':
        m,score = nerve(features,c['penalty'],c['radius'])
        return m if score>=c['gate'] else np.zeros_like(m)
    return {'chase_db1':chase,'duke_dme':duke,'octa500_faz':faz}[task](features,**c).astype('uint8')

class Predictor:
    def __init__(self,task,settings):
        self.task,self.settings = task,settings

    def predict(self,image,prompt: Prompt | None=None):
        if prompt is not None:
            raise ValueError('No prompts for classical V3')
        mask = segment(self.task,prepare(self.task,image),self.settings)
        # The delivered ultrasound recipe works on a fixed 580x420 canvas.
        # Restore uploaded images to their original space without changing
        # predictions on the frozen 580x420 dataset.
        if self.task == 'ultrasound' and mask.shape != image.shape[:2]:
            mask = cv.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv.INTER_NEAREST)
        validate_mask(mask,image.shape[:2])
        return mask

def load_model(*,task_id,device,checkpoint_path=None,config_path=None):
    if config_path is None:
        raise ValueError('A task config_path is required')
    c = json.loads(Path(config_path).read_text(encoding='utf-8-sig'))
    if (task_id not in {'chase_db1', 'duke_dme', 'ultrasound', 'octa500_faz'}
            or c.get('task_id')!=task_id or c.get('model_id')!='member_a_v3'
            or str(c.get('spec_version'))!='1.3' or device!='cpu'
            or checkpoint_path is not None or c.get('checkpoint_path') is not None
            or c.get('checkpoint_sha256') is not None):
        raise ValueError('Requires matching task, CPU and no checkpoint')
    return Predictor(task_id,c['settings'])
