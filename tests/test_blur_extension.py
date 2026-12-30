import unittest
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from PIL import Image

from dr import blur_extension as x
from dr import blur_contrasts as s


class Extension(unittest.TestCase):
    def test_paired_resampling(self):
        obs = s.summarize(['a','a','b'],[0,0,-100],27)
        self.assertAlmostEqual(obs['estimate'],-100/3)
        self.assertEqual(obs['equal_group'],-50)
        self.assertEqual(obs['omit_min'],-100)
        self.assertEqual(obs['draws'],10000)
        self.assertEqual(s.summarize(['x'],[2])['draws'],0)

    def test_pair_keys_and_exhaustive_contrasts(self):
        rows = []
        for i in range(3):
            for kind in [*s.RADII,'matched_fixed','fixed','multiple']:
                for level in (2,5):
                    for c in range(3 if kind=='multiple' else 2):
                        hit = int(c>0 or kind=='half' or level==2)
                        rows.append(dict(image=str(i),component=1,kind=kind,level=level,
                              control=c,kept=hit,x=10,y=10+c*100,radius=12,fp=1,area=100,alpha=.5))
        df = pd.DataFrame(rows)
        # Reference table from original stage, with real CSV type conversion.
        orig = pd.DataFrame(x.rep.report_views(rows,pd.DataFrame(index=pd.MultiIndex.from_tuples(
            [('other',1)],names=['image','component']),columns=range(4))))
        orig['level'] = orig.level.astype(str)
        own = orig[orig.cohort=='own'].set_index(['kind','level'])
        results = s.paired(df.sample(frac=1,random_state=11),own,11)
        self.assertEqual(len(results),15)
        item = next(a for a in results if a['metric']=='equal_minus_half' and a['level']=='5-2')
        self.assertEqual(item['estimate'],-100)
        with self.assertRaises(ValueError):
            s.paired(df.iloc[1:],own,11)
        df.loc[1,'x']+=1
        with self.assertRaises(ValueError):
            s.paired(df,own,11)

    def test_rules_and_giant_predictions(self):
        y = np.zeros((30,30),int)
        y[3:7,3:7] = 1
        y[20:24,20:24] = 2
        a = np.bincount(y.ravel())
        p = np.ones_like(y,dtype=float)
        got,diag = x.score_rules(p,y,a,.5,x.RULES)
        self.assertEqual(got['overlap'],({1},0))
        for rule in ('iou10','iou25','centroid'):
            self.assertEqual(got[rule],(set(),1))
        self.assertEqual(diag['largest_fraction'],1)
        p[:] = 0
        p[3,3] = .5
        got,_ = x.score_rules(p,y,a,.5,x.RULES)
        self.assertEqual(got['coverage25'],(set(),1))
        self.assertEqual(got['overlap'],({1},0))
        for tau in [0,.5,1]:
            for n in range(5):
                p = np.random.default_rng(n).random(y.shape)
                ref,_,count = x.rep.matches(p,y,tau)
                self.assertEqual(x.score_rules(p,y,a,tau,x.RULES)[0]['overlap'],(ref,count-len(ref)))

    def test_tiling_and_families(self):
        import torch
        from unittest.mock import patch
        torch.set_num_threads(1)
        class Stub(torch.nn.Module):
            def forward(self,z):
                return -z[:,:1]*4
        im = np.full((640,640,3),190,'uint8')
        im[311:319,301:309] = 45
        model = Stub()
        cache = x.Tiles(model,im,'cpu')
        altered = im.copy()
        altered[301:320,303:309] = 85
        with patch.object(x.rep,'W',640):
            self.assertTrue(np.array_equal(cache(altered,(310,310)),x.rep.predict(model,altered,'cpu')))
        masks = np.stack([np.zeros_like(im[:,:,0],bool), im[:,:,0]<100])
        args = (Image.fromarray(im),masks,model,'cpu','A','G',[dict(budget=1.,tau=.5),dict(budget=4.,tau=.5)])
        run = x.evaluate_eye(*args,False)
        import json
        json.dumps(run,allow_nan=False)
        summary, report = x.aggregate(pd.DataFrame(run['clean']),pd.DataFrame(run['views']),False)
        self.assertEqual(len(summary),10)
        self.assertEqual(set(report.family),{'motion','defocus','contrast'})
        self.assertEqual(len(set(row['angle_rad'] for row in run['views'] if row['family']=='motion')),1)
        ext = x.evaluate_eye(*args,True)
        self.assertEqual(len(ext['views']),2)
        self.assertEqual(ext['views'][0]['budget'],1.)
        masks[:] = False
        result = x.evaluate_eye(*args,True)
        _,empty = x.aggregate(pd.DataFrame(result['clean']),pd.DataFrame(result['views']),True)
        self.assertEqual(empty.status.iloc[0],'no_eligible')

    def test_manifest_and_registration(self):
        with tempfile.TemporaryDirectory() as temp:
            src = Path(temp)
            image = Image.new('RGB',(80,80),'white')
            image.save(src/'image.png')
            for k in ('he','ma'):
                Image.new('L',(80,80),0).save(src/(k+'.png'))
            m = src/'map.csv'
            m.write_text('image,patient,path,haemorrhage,ma\n001,p1,image.png,he.png,ma.png\n')
            df,hashes = x.inputs(src,m,{'files':{}})
            self.assertEqual(df.image.iloc[0],'001')
            self.assertEqual(df.group.iloc[0],'p1')
            self.assertFalse(x.registered(next(df.itertuples()),True)[1].any())
            with self.assertRaises(ValueError):
                x.inputs(src,m,{'files':hashes})
            Image.new('L',(80,81)).save(src/'ma.png')
            with self.assertRaises(ValueError):
                x.registered(next(df.itertuples()),True)

