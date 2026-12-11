"""Generate aggregate sampling precision and observed-coverage audits."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

p=argparse.ArgumentParser()
p.add_argument('sampling_key',type=Path)
p.add_argument('validation_results',type=Path)
p.add_argument('corpus',type=Path)
p.add_argument('output',type=Path)
a=p.parse_args()
a.output.mkdir(exist_ok=True,parents=True)
key=pd.read_csv(a.sampling_key)
assert key.blind_id.is_unique
m=key.groupby('month').agg(eligible_n=('eligible_month_n','first'),
                           sample_n=('blind_id','size'),weight=('weight','first'))
assert len(m)==11 and m.sample_n.eq(150).all()
assert np.allclose(m.weight,m.eligible_n/m.sample_n)
m['sampling_fraction']=m.sample_n/m.eligible_n
m['worst_case_normal_half_width_pp']=100*1.96*np.sqrt(.25/m.sample_n*(m.eligible_n-m.sample_n)/(m.eligible_n-1))
human=pd.read_excel(a.validation_results,sheet_name='Monthly prevalence').query("method=='human'").copy()
for d,block in human.groupby('domain'):
    cols=['n_known','estimated_share','estimated_share_lo','estimated_share_hi']
    b=block.set_index('month')[cols].add_prefix(d+'_')
    b[d+'_observed_half_width_pp']=50*(b[d+'_estimated_share_hi']-b[d+'_estimated_share_lo'])
    m=m.join(b)
m.to_csv(a.output/'Monthly_Sampling_Precision.csv')
pd.DataFrame([{'sample_n':len(key),'eligible_n':int(m.eligible_n.sum()),
               'kish_weight_only_effective_n':float(key.weight.sum()**2/(key.weight**2).sum())}]).to_csv(a.output/'Sampling_Design_Summary.csv',index=False)
d=pd.read_excel(a.corpus,usecols=['Created At'])
dates=pd.to_datetime(d['Created At'],format='%a %b %d %H:%M:%S %z %Y',utc=True)
coverage=dates.dt.floor('D').value_counts().sort_index()
days=pd.date_range(coverage.index.min(),coverage.index.max(),freq='D')
coverage.reindex(days,fill_value=0).rename_axis('date_utc').rename('retained_posts').to_csv(a.output/'Retained_Daily_Coverage.csv')
