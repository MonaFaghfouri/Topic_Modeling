from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
import sys

a_path,b_path,adj_path,key_path,out=map(Path,sys.argv[1:6])
a,b=[pd.read_excel(f).set_index('blind_id') for f in (a_path,b_path)]
j=pd.read_excel(adj_path,sheet_name='داوری').set_index('blind_id')
key=pd.read_csv(key_path).set_index('blind_id')
assert all(d.index.is_unique for d in (a,b,j,key)) and set(a.index)==set(b.index)==set(key.index)
a,b=a.loc[key.index],b.loc[key.index]
assert a.text.equals(b.text)
fields=['economic_0_1_uncertain','environmental_0_1_uncertain']
a,b=a[fields].astype(str),b[fields].astype(str)
valid={'0','1','uncertain'}
assert all(set(t[c])<=valid for t in (a,b) for c in fields)
need=a.ne(b)|a.eq('uncertain')|b.eq('uncertain')
assert set(j.index)==set(need.index[need.any(axis=1)])
source=pd.read_excel(a_path).set_index('blind_id')
assert j.iloc[:,0].equals(source.loc[j.index,'text'])
final=a.copy()
for c,l,r,f in zip(fields,[1,4],[2,5],[3,6]):
 assert j.iloc[:,l].astype(str).equals(a.loc[j.index,c])
 assert j.iloc[:,r].astype(str).equals(b.loc[j.index,c])
 decision=j.iloc[:,f].astype(str)
 assert set(decision)<=valid
 unchanged=~need.loc[j.index,c]
 assert decision[unchanged].equals(a.loc[j.index,c][unchanged])
 final.loc[j.index,c]=decision
assert len(key)==1650 and (key.groupby('month').size()==150).all()
assert np.allclose(key.weight,key.eligible_month_n/key.sample_month_n)
final.to_csv(out/'Final_Labels_PRIVATE.csv')
rng=np.random.default_rng(20261211)
w=key.weight.to_numpy()
nboot=4000
weights=np.empty((nboot,len(w)))
for m,block in key.groupby('month',sort=True):
 ix=key.index.get_indexer(block.index)
 n=len(ix); N=int(block.eligible_month_n.iloc[0])
 counts=rng.multinomial(n,np.full(n,1/n),size=nboot)
 weights[:,ix]=w[ix]*(1+np.sqrt(n*(N-n)/(N*(n-1)))*(counts-1))
metrics=[]; monthly=[]; concord=[]; paired=[]; gaps=[]; unresolved=[]
series={}
def bounds(x):return np.nanquantile(x,[.025,.975])
def ratio(x,y):
 with np.errstate(divide='ignore',invalid='ignore'):return x/y
def addinterval(row,name,v):
 row[name+'_lo'],row[name+'_hi']=bounds(v)
for d,c in zip(['economic','environmental'],fields):
 known=final[c].ne('uncertain').to_numpy()
 label=final[c].eq('1').to_numpy(dtype=float)
 wk=w*known; bk=weights*known
 concord.append(dict(domain=d,n=len(w),agreement=(a[c]==b[c]).mean(),kappa=cohen_kappa_score(a[c],b[c]),adjudicated_fields=need[c].sum(),uncertain_final=sum(~known),positive_final=sum(label)))
 unresolved.append(dict(domain=d,unresolved=sum(~known),weighted_known_prevalence=wk@label/wk.sum(),all_sample_lower=w@label/w.sum(),all_sample_upper=w@(label+(~known))/w.sum()))
 models={m:key[d+'_'+m].to_numpy(dtype=float) for m in ['literal','default','matched','pcc_probability']}
 ref=w@label/wk.sum(); refboot=ratio(bk@label,bk.sum(axis=1))
 rr=dict(domain=d,method='human',n_known=sum(known),n_uncertain=sum(~known),estimated_share=ref)
 addinterval(rr,'estimated_share',refboot);metrics.append(rr)
 for m,p in models.items():
  rate=wk@p/wk.sum(); boot=ratio(bk@p,bk.sum(axis=1)); err=p-label
  row=dict(domain=d,method=m,n_known=sum(known),n_uncertain=sum(~known),estimated_share=rate,full_sample_estimated_share=w@p/w.sum(),signed_bias=rate-ref,brier=wk@(err**2)/wk.sum())
  addinterval(row,'estimated_share',boot);addinterval(row,'signed_bias',boot-refboot);addinterval(row,'brier',ratio(bk@(err**2),bk.sum(axis=1)))
  if m!='pcc_probability':
   indicators=np.column_stack(((label==1)&(p==1),(label==0)&(p==1),(label==1)&(p==0),(label==0)&(p==0)))
   tp,fp,fn,tn=wk@indicators
   tpb,fpb,fnb,tnb=(bk@indicators).T
   for k,v in zip(('tp','fp','fn','tn'),(known.astype(int)@indicators.astype(int)).tolist()):row[k]=v
   for name,v,ba in [('accuracy',(tp+tn)/(tp+fp+fn+tn),ratio(tpb+tnb,tpb+fpb+fnb+tnb)),('precision',tp/(tp+fp),ratio(tpb,tpb+fpb)),('recall',tp/(tp+fn),ratio(tpb,tpb+fnb)),('balanced_accuracy',(tp/(tp+fn)+tn/(tn+fp))/2,(ratio(tpb,tpb+fnb)+ratio(tnb,tnb+fpb))/2),('f1',2*tp/(2*tp+fp+fn),ratio(2*tpb,2*tpb+fpb+fnb))]:
    row[name]=v;addinterval(row,name,ba)
  metrics.append(row)
  if m!='literal':
   lit=models['literal']
   row=dict(domain=d,method=m,paired_share_difference=wk@(p-lit)/wk.sum(),paired_brier_difference=wk@((p-label)**2-(lit-label)**2)/wk.sum())
   addinterval(row,'paired_share_difference',ratio(bk@(p-lit),bk.sum(axis=1)))
   addinterval(row,'paired_brier_difference',ratio(bk@((p-label)**2-(lit-label)**2),bk.sum(axis=1)))
   paired.append(row)
 for m,p in {'human':label,**models}.items():
  values=[]; samples=[]
  for t in range(1,12):
   ix=key.month.eq(t).to_numpy()
   k=wk[ix];bs=bk[:,ix];q=p[ix]
   rate=k@q/k.sum(); boot=ratio(bs@q,bs.sum(axis=1))
   row=dict(domain=d,method=m,month=t,sample_n=sum(ix),n_known=sum(known[ix]),eligible_n=int(key.loc[ix,'eligible_month_n'].iloc[0]),estimated_share=rate)
   addinterval(row,'estimated_share',boot)
   monthly.append(row); values.append(rate);samples.append(boot)
  cv=lambda x:np.std(x,axis=0)/np.mean(x,axis=0)
  series[d,m]=(cv(np.array(values)),cv(np.array(samples)))
for m in ['human','literal','default','matched','pcc_probability']:
 a1,a2=series['economic',m],series['environmental',m]
 delta=a1[0]-a2[0]; boot=a1[1]-a2[1]
 row=dict(method=m,economic_cv=a1[0],environmental_cv=a2[0],cv_gap=delta)
 addinterval(row,'cv_gap',boot)
 if m!='human':
  h1,h2=series['economic','human'],series['environmental','human']
  row['cv_gap_minus_human']=delta-(h1[0]-h2[0])
  addinterval(row,'cv_gap_minus_human',boot-(h1[1]-h2[1]))
 gaps.append(row)
with pd.ExcelWriter(out/'Independent_Validation_Results.xlsx',engine='openpyxl') as writer:
 readme=pd.DataFrame({'Item':['Sampling','Primary target','Weights','Uncertainty','Comparability','Scope','Label provenance','File content'],
 'Description':['1,650 posts; 150 per month from previously unseen usernames','Adjudicated domain labels; uncertain excluded separately per domain','Eligible month population / 150','4,000 independently resampled month strata; finite-population rescaling; fixed scores and labels','Methods evaluated on the same determinate posts within domain; the two domain masks may differ','Observed retained corpus of eligible previously unseen accounts only; no retraining or label-error variance','Two human annotation files as reported by the author, followed by supplied adjudication','No post text, item identifiers or item-level model predictions']})
 readme.to_excel(writer,sheet_name='Readme',index=False)
 writer.sheets['Readme'].column_dimensions['A'].width=24
 writer.sheets['Readme'].column_dimensions['B'].width=115
 for name,result in [('Agreement',concord),('Weighted metrics',metrics),('Monthly prevalence',monthly),('CV contrasts',gaps),('Paired comparisons',paired),('Unknown sensitivity',unresolved)]:
  df=pd.DataFrame(result);df.to_excel(writer,sheet_name=name,index=False)
  s=writer.sheets[name];s.freeze_panes='C2';s.auto_filter.ref=s.dimensions
  for cells in s.columns:
   s.column_dimensions[cells[0].column_letter].width=min(39,max(13,len(str(cells[0].value))+2))
 print(pd.DataFrame(concord).to_string(index=False))
 print(pd.DataFrame(metrics)[['domain','method','estimated_share','signed_bias','accuracy','balanced_accuracy','brier']].to_string(index=False))
 print(pd.DataFrame(gaps).to_string(index=False))
