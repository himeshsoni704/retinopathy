"""Tiny logic fixtures only. These do not represent study observations."""
from itertools import product
import unittest
import pandas as pd
import numpy as np
from dr.blur_audit import pivot,summarize,verify_original,sha,mask_areas

def example():
    # groups of unequal sizes with a placement difference that is constant across levels
    rows=[]
    for (g,c),v in zip([('A',1),('A',2),('B',1),('C',1)],[(1,1,0,0),(0,1,0,1),(1,0,1,0),(0,1,0,1)]):
        for (s,a),h in zip(product([2,5],['target','control']),v):
            rows.append([g,'src'+g,c,s,a,h,'haemorrhage'])
    return pd.DataFrame(rows,columns='patient image component level arm retained lesion'.split())

class Checks(unittest.TestCase):
    def test_cells_and_clusters(self):
        p=pivot(example())
        cells,stats,inf=summarize(p)
        self.assertEqual(list(cells.iloc[0,3:7]),[1,1,2,0])
        self.assertEqual(list(cells.iloc[1,3:7]),[0,1,2,1])
        self.assertEqual(stats.estimate.iloc[4],-25)
        self.assertEqual(stats.draws.iloc[4],10000)
        self.assertAlmostEqual(inf.equal_eye_point.iloc[0],-100/6)
        np.testing.assert_allclose(stats.iloc[-1,1:4].to_numpy(float),0,atol=1e-12)
        self.assertRaises(ValueError,verify_original,p)
        pd.testing.assert_frame_equal(stats,summarize(pivot(example().sample(frac=1,random_state=3)))[1])
    def test_breaks(self):
        d=example()
        self.assertRaises(ValueError,pivot,d.iloc[1:])
        self.assertRaises(ValueError,pivot,pd.concat([d,d]))
        self.assertRaises(ValueError,pivot,d.assign(retained=2))
    def test_bounds(self):
        for n,t,c,expected in [(114,88,113,[(87,88),(0,1),(25,26),(0,1)]),(114,33,111,[(30,33),(0,3),(78,81),(0,3)])]:
            feasible=[(b,t-b,c-b,n-t-c+b) for b in range(n+1) if min(t-b,c-b,n-t-c+b)>=0]
            self.assertEqual([(min(x),max(x)) for x in zip(*feasible)],expected)
    def test_ties(self):
        from dr.blur_validation import assignments
        gt=np.array([[1,1,2],[0,0,2]])
        pred=np.array([[1,1,1],[0,0,1]])
        self.assertEqual(assignments(pred,gt,True),{1})
        self.assertEqual(assignments(pred*0,gt,False),set())
        pred[0,0]=0
        self.assertEqual(assignments(pred,gt,False),{2})
        self.assertEqual(assignments(pred,gt,True),{2})
    def test_grid(self):
        from PIL import Image
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as d:
            d=Path(d)
            mask=np.zeros((9,9),dtype=np.uint8)
            mask[2,2]=255
            mask[4:6,4:6]=255
            Image.fromarray(mask).save(d/'m.png')
            Image.new('RGB',(9,9),'white').save(d/'p.png')
            m=pd.DataFrame(dict(patient=list('ABCDEFGHIJKLMNOPQRSTUVWXYZ')+['ZZ']))
            m['image']='src'+m.patient
            m['path']='p.png'
            m['haemorrhage']='m.png'
            f=d/'mini.csv'
            m.to_csv(f,index=False)
            cfg=dict(cohorts={'fresh_lesions':sha(f)},canvas=9)
            areas=mask_areas(f,cfg,m.assign(annotated=2),pivot(example()))
            self.assertEqual(areas.tolist(),[1,4,1,1])
if __name__=='__main__': unittest.main()
