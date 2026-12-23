"""Secondary ultrasound ablation. Select only from stored validation scores."""
from pathlib import Path
import json,sys,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools import run_a_v3 as v

def select_gate(task,d):
    scores=json.loads(scores_path.read_text())
    floor=.95*max(a['positive_dice'] for a in scores)
    eligible=[a for a in scores if a['positive_dice']>=floor]
    v.save(d/'validation.json',eligible)
    return min(eligible,key=lambda a:(a['neg_fp'],-a['positive_dice']))

if __name__=='__main__':
    v.cv2.setNumThreads(1)
    v.OUT=Path(sys.argv[1]).resolve()
    v.select=select_gate
    # Use a separate experiment directory. Preserve the original candidate sweep.
    original=v.OUT
    scores_path=original/'ultrasound/validation.json'
    v.OUT=original/'gate_ablation'
    v.OUT.mkdir()
    v.save(v.OUT/'run_meta.json',dict(command=sys.argv,source_sha256=v.sha256(Path(__file__)),
        validation_sha256=v.sha256(scores_path),parent_meta='../run_meta.json',
        rule='Minimize validation negative FP under 95% retention of best positive Dice'))
    v.table(v.OUT/'summary.csv',[v.run(v.US)])
