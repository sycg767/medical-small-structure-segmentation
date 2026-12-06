import unittest
import numpy as np
from shared.contracts import Prompt, validate_image, validate_mask, validate_prompt
from shared.metrics import evaluate
from shared.aggregate import summarize

class TestShared(unittest.TestCase):
    def setUp(self):
        self.z=np.zeros((8,8),np.uint8); self.a=self.z.copy(); self.a[1,1]=1
    def test_perfect(self):
        r=evaluate(self.a,self.a)
        self.assertEqual([r[k] for k in ('dice','iou','precision','recall','hd95')],[1,1,1,1,0])
    def test_partial(self):
        p=self.a.copy(); p[1,2]=1
        r=evaluate(p,self.a)
        self.assertAlmostEqual(r['dice'],2/3); self.assertEqual(r['iou'],.5); self.assertEqual(r['precision'],.5); self.assertEqual(r['recall'],1)
    def test_both_empty(self):
        r=evaluate(self.z,self.z); self.assertEqual((r['dice'],r['iou'],r['precision'],r['recall'],r['hd95']),(1,1,None,None,None))
    def test_miss(self):
        r=evaluate(self.z,self.a); self.assertEqual((r['dice'],r['iou'],r['precision'],r['recall'],r['hd95']),(0,0,None,0,None))
    def test_false_positive(self):
        r=evaluate(self.a,self.z); self.assertEqual((r['dice'],r['iou'],r['precision'],r['recall'],r['hd95']),(0,0,0,None,None))
    def test_distance(self):
        p=self.z.copy(); p[4,5]=1; self.assertEqual(evaluate(p,self.a)['hd95'],5)
    def test_directed_percentile(self):
        p=self.z.copy(); p[1,1:7]=1
        self.assertAlmostEqual(evaluate(p,self.a)['hd95'],4.75)
        self.assertAlmostEqual(evaluate(self.a,p)['hd95'],4.75)
    def test_invalid(self):
        for x in (self.a.astype(float),self.a*255,self.a[:,:,None],np.zeros((2,2),np.uint8)):
            with self.assertRaises(ValueError): evaluate(x,self.a)
        with self.assertRaises(ValueError): validate_image(self.a)
        validate_image(np.zeros((8,8,3),np.uint8)); validate_mask(self.a,(8,8))
    def test_prompt(self):
        validate_prompt(Prompt(((0,0,8,8),),'manual'),(8,8)); validate_prompt(Prompt((),'auto'),(8,8))
        for p in (Prompt((),'oracle'),Prompt(((0,0,9,8),),'auto'),Prompt(((1,1,1,5),),'manual')):
            with self.assertRaises(ValueError): validate_prompt(p,(8,8))
    def test_aggregate(self):
        records=[dict(evaluate(p,g),sample_id=str(i),patient_id=pid,status='ok') for i,(p,g,pid) in enumerate([(self.a,self.a,'A'),(self.a,self.a,'A'),(self.z,self.a,'B'),(self.z,self.z,'C')])]
        s=summarize(records,expected_sample_ids={'0','1','2','3'})
        d=s['all']['metrics']['dice']; self.assertAlmostEqual(d['patient_macro'],2/3); self.assertAlmostEqual(d['image_macro'],.75)
        self.assertEqual(s['gt_positive']['n_images'],3); self.assertEqual(s['all']['metrics']['hd95']['n_valid_images'],2)
        self.assertEqual(s['all']['n_complete_misses'],1)
        with self.assertRaises(ValueError): summarize(records,expected_sample_ids={'0'})
        with self.assertRaises(ValueError): summarize(records+[records[0]])
        with self.assertRaises(ValueError): summarize([dict(records[0],status='error')])

if __name__ == '__main__': unittest.main()
