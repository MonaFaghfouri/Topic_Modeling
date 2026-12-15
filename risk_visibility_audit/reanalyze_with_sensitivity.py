from pathlib import Path
import argparse,re
import numpy as np,pandas as pd
from docx import Document
from sklearn.metrics import cohen_kappa_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from scipy.stats import fisher_exact,binomtest
from scipy.stats.contingency import odds_ratio
p=argparse.ArgumentParser()
for n in ['gold','rater2','initial','adjudication','corpus','dictionary','output']:p.add_argument('--'+n,required=True,type=Path)
a=p.parse_args();out=a.output;out.mkdir(exist_ok=True,parents=True)
g=pd.read_excel(a.gold).set_index('Sample_ID');b=pd.read_excel(a.rater2).set_index('شناسه').loc[g.index];j=pd.read_excel(a.adjudication,sheet_name='Adjudication');i=pd.read_excel(a.initial,sheet_name='Adjudication')
keys=['شناسه','متغیر','ارزیاب ۱','ارزیاب ۲'];assert j[keys].equals(i[keys]);assert len(g)==500 and len(j)==765 and not j.duplicated(['شناسه','متغیر']).any()
assert g['متن توییت'].equals(b['متن اصلی'])
# Normalize column names only, preserving code values.
canon=lambda s:s.replace('\u200c','')
b=b.rename(columns=canon);r1=b.copy();f=b.copy()
for z in j.itertuples(index=False,name=None):
 id,_,var,x,y,decision,*rest=z;var=canon(var)
 assert b.loc[id,var]==y,(id,var)
 r1.loc[id,var]=x;f.loc[id,var]=decision
assert j['تصمیم نهایی داور'].notna().all()
# Reconstructed agreed cells are retained. No new labels inferred.
f.to_csv(out/'Final_Semantic_Labels_PRIVATE.csv',encoding='utf-8-sig')
orig=g['برچسب مرجع نهایی'];sem=f['حوزه ریسک']
pd.crosstab(orig.rename('original'),sem.rename('semantic')).to_csv(out/'reference_transition.csv')
agreement=[]
for name,x,y in [('Original independent raters',g.Coder_1,g.Coder_2),('Semantic independent raters (reconstructed)',r1['حوزه ریسک'],b['حوزه ریسک']),('Original versus semantic adjudicated',orig,sem)]:
 agreement.append(dict(reference=name,n=len(x),agreement=float(np.mean(x==y)),kappa=cohen_kappa_score(x,y)))
pd.DataFrame(agreement).to_csv(out/'human_agreement.csv',index=False)
features=['نوع بیان','ابهام معنایی','وابستگی به بافت','استعاره','عبارت چندکلمه‌ای','تنوع نوشتاری']
norm=lambda x:' '.join(str(x).translate(str.maketrans({'ي':'ی','ى':'ی','ك':'ک','‌':' ','ـ':''})).split())
c=pd.read_excel(a.corpus);texts=c['Original Text'].map(norm);unique=texts[~texts.duplicated(keep=False)]
idx=g['متن توییت'].map(norm).map(pd.Series(unique.index,index=unique));assert idx.notna().all() and idx.is_unique
groups=c.Username.astype('string').fillna(pd.Series('unlinked:'+c.index.astype(str),index=c.index)).iloc[idx.astype(int)].to_numpy()
ref=orig.ne('نامشخص').to_numpy();semknown=sem.ne('نامشخص').to_numpy();common=ref&semknown
text=g['متن توییت'].map(norm).to_numpy()
rows=next(t.rows for t in Document(a.dictionary).tables if t.cell(0,2).text=='Persian Keywords')
rng=np.random.default_rng(20261209);bench=[];fa=[];tests=[];composite=[];paired=[];sensitivity=[]
def make(kind):return make_pipeline(TfidfVectorizer(analyzer=kind,ngram_range=(1,2) if kind=='word' else (2,5),min_df=2,sublinear_tf=True),LinearSVC(C=1,class_weight='balanced',random_state=42))
def met(tp,fp,fn,tn):
 with np.errstate(divide='ignore',invalid='ignore'):
  recall=tp/(tp+fn)
  return dict(accuracy=(tp+tn)/(tp+fp+fn+tn),precision=tp/(tp+fp),recall=recall,f1=2*tp/(2*tp+fp+fn),balanced_accuracy=(recall+tn/(tn+fp))/2)
def cluster_score(mask,pos,pr,groups):
 # Null-intercept score for miss outcome; wild sign weights shared within observed username.
 x=pos[mask].astype(float);y=(pr[mask]==0).astype(float)
 if len(x)==0 or len(np.unique(x))<2 or len(np.unique(y))<2:return np.nan,0
 score=(x-x.mean())*(y-y.mean())
 u=pd.Series(score,index=groups[mask]).groupby(level=0).sum().to_numpy()
 if np.allclose(u,0):return np.nan,len(u)
 rng=np.random.default_rng(20261215)
 observed=abs(u.sum());exceed=0
 for _ in range(20):
  exceed+=int((np.abs(rng.choice([-1,1],size=(1000,len(u)))@u)>=observed-1e-12).sum())
 return (1+exceed)/20001,len(u)
def fisher(tab):
 if min(sum(tab[0]),sum(tab[1]),tab[0][0]+tab[1][0],tab[0][1]+tab[1][1])==0:return dict(odds_ratio=np.nan,odds_lo=np.nan,odds_hi=np.nan,p=np.nan)
 ci=odds_ratio(tab).confidence_interval();z=fisher_exact(tab)
 return dict(odds_ratio=z.statistic,odds_lo=ci.low,odds_hi=ci.high,p=z.pvalue)
for domain,lab,rs in [('Economic','اقتصادی',rows[10:]),('Environmental','محیط‌زیستی',rows[1:10])]:
 terms=[norm(z) for rr in rs for z in rr.cells[2].text.split('،')]
 regex='|'.join(map(re.escape,terms))
 y=orig.isin([lab,'هر دو']).to_numpy(int);ys=sem.isin([lab,'هر دو']).to_numpy(int)
 flags={'literal':pd.Series(text).str.contains(regex).to_numpy(int),'boundary':pd.Series(text).str.contains(r'(?<!\w)(?:'+regex+r')(?!\w)').to_numpy(int)}
 for name in ['word_svm','character_svm','pcc_probability_at_0.5']:flags[name]=np.full(len(g),-1)
 ii=np.flatnonzero(ref)
 for k,(tr,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(text[ii],y[ii],groups[ii])):
  train,test=ii[tr],ii[te]
  assert not set(groups[train])&set(groups[test])
  for name,kind in [('word_svm','word'),('character_svm','char')]:
   mdl=make(kind).fit(text[train],y[train]);flags[name][test]=mdl.predict(text[test])
   if kind=='word':
    inner=np.empty(len(train))
    for tr2,te2 in StratifiedGroupKFold(4,shuffle=True,random_state=400+k).split(text[train],y[train],groups[train]):
     mm=make('word').fit(text[train[tr2]],y[train[tr2]]);inner[te2]=mm.decision_function(text[train[te2]])
    cal=LogisticRegression().fit(inner[:,None],y[train]);flags['pcc_probability_at_0.5'][test]=(cal.predict_proba(mdl.decision_function(text[test])[:,None])[:,1]>=.5).astype(int)
 for method,pr in flags.items():
  if method=='literal':continue
  orig_ok=flags['literal'][ref]==y[ref];other_ok=pr[ref]==y[ref]
  gains=int((~orig_ok&other_ok).sum());losses=int((orig_ok&~other_ok).sum())
  effect=other_ok.astype(int)-orig_ok.astype(int)
  per_account=pd.Series(effect,index=groups[ref]).groupby(level=0).sum().to_numpy()
  active=per_account[per_account!=0];srng=np.random.default_rng(20261211)
  flip=np.abs(srng.choice([-1,1],size=(20000,len(active)))@active)
  paired.append(dict(domain=domain,method=method,n=int(ref.sum()),gains=gains,losses=losses,accuracy_delta=effect.mean(),p=binomtest(gains,gains+losses).pvalue if gains+losses else 1.,account_signflip_p=(1+int((flip>=abs(sum(active))).sum()))/20001))
 for name,mask,target in [('original_498',ref,y),('original_common',common,y),('semantic_common',common,ys)]:
  code=pd.factorize(groups[mask])[0];ww=rng.poisson(1,(2000,code.max()+1))[:,code]
  for method,pr in flags.items():
   z=target[mask];pp=pr[mask];assert (pp>=0).all()
   inds=[((z==x)&(pp==v)).astype(int) for x,v in [(1,1),(0,1),(1,0),(0,0)]]
   counts=[int(v.sum()) for v in inds];m=met(*counts);boot=met(*[ww@v for v in inds])
   for key,v in boot.items():m[key+'_lo'],m[key+'_hi']=np.nanquantile(v,[.025,.975])
   bench.append(dict(reference=name,domain=domain,method=method,n=int(mask.sum()),**dict(zip(['tp','fp','fn','tn'],counts)),**m))
 applicable=[];positive=[];concordant=[];kap=[]
 for n in features:
  col=canon(n+' - '+lab);x=r1[col];z=b[col];v=f[col]
  pos=['غیرمستقیم','هر دو'] if n=='نوع بیان' else ['بله'];neg=['مستقیم'] if n=='نوع بیان' else ['خیر']
  joint=x.isin(pos+neg)&z.isin(pos+neg)
  fa.append(dict(domain=domain,feature=n,final_applicable=int(v.isin(pos+neg).sum()),final_feature_positive=int(v.isin(pos).sum()),joint_applicable=int(joint.sum()),agreement_joint=float((x[joint]==z[joint]).mean()),kappa_joint=cohen_kappa_score(x[joint],z[joint])))
  applicable.append(v.isin(pos+neg).to_numpy());positive.append(v.isin(pos).to_numpy());concordant.append((joint & x.eq(z) & v.eq(x)).to_numpy());kap.append(cohen_kappa_score(x[joint],z[joint]))
 # The common determinate posts are the same for every detector, restricted to semantic positives.
 active=common&(ys==1)
 for method,pr in flags.items():
  for n,ap,pos in zip(features,applicable,positive):
   counts=[int((active&mask&(pr==v)).sum()) for mask,v in [(pos&ap,0),(pos&ap,1),(~pos&ap,0),(~pos&ap,1)]]
   tests.append(dict(domain=domain,method=method,feature=n,positive_fn=counts[0],positive_tp=counts[1],negative_fn=counts[2],negative_tp=counts[3],excluded=int(active.sum())-sum(counts),**fisher([counts[:2],counts[2:]])))
  # Family-specific sensitivity: paired initial/consensus feature codes and moderate agreement threshold.
  for name,ap,pos,agr,kappa in zip(features,applicable,positive,concordant,kap):
   for spec,mask in [('all_features_cluster',active&ap),('concordant_codes',active&ap&agr),('kappa_at_least_0.60',active&ap if kappa>=.60 else np.zeros(len(g),bool))]:
    counts=[int((mask&(pos==side)&(pr==v)).sum()) for side,v in [(True,0),(True,1),(False,0),(False,1)]]
    cp,ng=cluster_score(mask,pos,pr,groups)
    sensitivity.append(dict(family='individual',specification=spec,domain=domain,method=method,feature=name,kappa=kappa,n=int(mask.sum()),accounts=ng,positive_fn=counts[0],positive_tp=counts[1],negative_fn=counts[2],negative_tp=counts[3],cluster_p=cp,**fisher([counts[:2],counts[2:]])))
  for spec,subset in [('all_features_cluster',list(range(6))),('kappa_at_least_0.60',[q for q,k in enumerate(kap) if k>=.60]),('concordant_codes',list(range(6)))]:
   if not subset:continue
   ap2=np.all([applicable[q] for q in subset],axis=0)
   if spec=='concordant_codes':ap2&=np.all([concordant[q] for q in subset],axis=0)
   pos2=np.any([positive[q] for q in subset],axis=0);mask=active&ap2
   counts=[int((mask&(pos2==side)&(pr==v)).sum()) for side,v in [(True,0),(True,1),(False,0),(False,1)]]
   cp,ng=cluster_score(mask,pos2,pr,groups)
   sensitivity.append(dict(family='composite',specification=spec,domain=domain,method=method,feature='any of '+str(len(subset)),kappa=np.nan,n=int(mask.sum()),accounts=ng,positive_fn=counts[0],positive_tp=counts[1],negative_fn=counts[2],negative_tp=counts[3],cluster_p=cp,**fisher([counts[:2],counts[2:]])))
  ap=np.all(applicable,axis=0);pos=np.any(positive,axis=0)
  counts=[int((active&ap&mask&(pr==v)).sum()) for mask,v in [(pos,0),(pos,1),(~pos,0),(~pos,1)]]
  composite.append(dict(domain=domain,method=method,positive_fn=counts[0],positive_tp=counts[1],negative_fn=counts[2],negative_tp=counts[3],excluded=int(active.sum())-sum(counts),**fisher([counts[:2],counts[2:]])))
def adjust(rows):
 d=pd.DataFrame(rows);v=d.p.dropna().sort_values();n=len(v)
 d['adjusted_p']=np.nan
 if n:d.loc[v.index,'adjusted_p']=np.minimum(1,np.minimum.accumulate((v.to_numpy()*n/np.arange(1,n+1))[::-1])[::-1])
 return d
bb=pd.DataFrame(bench);bb['rank_balanced_accuracy']=bb.groupby(['reference','domain']).balanced_accuracy.rank(ascending=False,method='min').astype(int)
bb.to_csv(out/'benchmark_dual_reference.csv',index=False)
pd.DataFrame(fa).to_csv(out/'feature_coding_audit.csv',index=False)
adjust(tests).to_csv(out/'scmf_feature_tests.csv',index=False)
adjust(composite).to_csv(out/'scmf_composite_tests.csv',index=False)
pd_pair=pd.DataFrame(paired)
for col in ['p','account_signflip_p']:
 v=pd_pair[col].sort_values();n=len(v);pd_pair.loc[v.index,col+'_holm']=np.minimum(1,np.maximum.accumulate(v.to_numpy()*(n-np.arange(n))))
pd_pair.to_csv(out/'domain_paired.csv',index=False)
print('common',sum(common),'adjudicated',len(j))
print(pd.DataFrame(agreement).to_string(index=False))
for name,ds in [('feature',adjust(tests)),('composite',adjust(composite))]:print(name,len(ds),ds.p.notna().sum(),(ds.p<.05).sum(),(ds.adjusted_p<.05).sum())
print(bb[bb.rank_balanced_accuracy.eq(1)][['reference','domain','method','balanced_accuracy']].to_string(index=False))

sd=pd.DataFrame(sensitivity)
for (fam,spec),block in sd.groupby(['family','specification']):
 for col in ['p','cluster_p']:
  v=block[col].dropna().sort_values();n=len(v)
  if n:sd.loc[v.index,col+'_bh']=np.minimum(1,np.minimum.accumulate((v.to_numpy()*n/np.arange(1,n+1))[::-1])[::-1])
sd.to_csv(out/'Semantic_Account_Reliability_Sensitivity.csv',index=False)
for (fam,spec),block in sd.groupby(['family','specification']):
 print(fam,spec,len(block),block.cluster_p.notna().sum(),(block.cluster_p_bh<.05).sum(),(block.p_bh<.05).sum())
print(sd[sd.cluster_p_bh<.05][['family','specification','domain','method','feature','n','odds_ratio','cluster_p_bh']].to_string(index=False))
