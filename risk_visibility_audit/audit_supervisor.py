"""Run: python scmf_monthly.py INPUT_DIRECTORY OUTPUT_DIRECTORY"""
from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
import matplotlib.pyplot as plt

src,out=map(Path,sys.argv[1:3])
out.mkdir(parents=True,exist_ok=True)
trans=str.maketrans({'ي':'ی','ى':'ی','ك':'ک','‌':' ','ـ':''})
def norm(x):
    return ' '.join(str(x).translate(trans).split())

corpus=pd.read_excel(src/'tweets_cleaned_final_matched.xlsx')
text=corpus['Original Text'].map(norm)
keys=text[~text.duplicated(keep=False)]
account=corpus.Username.astype('string')
account=('username:'+account).fillna(pd.Series('unlinked:'+corpus.index.astype(str),index=corpus.index))
reference=pd.read_excel(src/'AI_Society_Final_500_Human_Gold_Standard.xlsx')
reference=reference[reference['برچسب مرجع نهایی']!='نامشخص'].reset_index(drop=True)
index=reference['متن توییت'].map(norm).map(pd.Series(keys.index,index=keys))
assert index.notna().all() and index.is_unique
idx=index.to_numpy(dtype=int)
groups=account.iloc[idx].to_numpy()
doc=Document(src/'AI_Society_Revised_Supplement(1).docx')
rows=next(list(t.rows) for t in doc.tables if t.cell(0,2).text=='Persian Keywords')
dates=pd.to_datetime(corpus['Created At'],utc=True,format='%a %b %d %H:%M:%S %z %Y').dt.tz_localize(None)
edges=pd.to_datetime(['2024-03-20','2024-04-20','2024-05-21','2024-06-21','2024-07-22','2024-08-22','2024-09-22','2024-10-22','2024-11-21','2024-12-21','2025-01-20','2025-02-19'])
month=pd.cut(dates,edges,right=False,labels=range(1,12)).astype(int).to_numpy()
pred={}
score={}
folds={}
checks=[]
for domain,label,dictionary in [('Economic','اقتصادی',rows[10:]),('Environmental','محیط‌زیستی',rows[1:10])]:
    terms=[norm(term) for r in dictionary for term in r.cells[2].text.split('،')]
    assert len(terms)==(61 if domain=='Economic' else 49)
    pred[domain,'Literal']=text.str.contains('|'.join(map(re.escape,terms))).to_numpy()
    y=reference['برچسب مرجع نهایی'].isin([label,'هر دو']).to_numpy()
    margins=np.full((5,len(text)),np.nan)
    splitter=StratifiedGroupKFold(5,shuffle=True,random_state=42)
    for k,(train,test) in enumerate(splitter.split(text.iloc[idx],y,groups)):
        model=make_pipeline(TfidfVectorizer(analyzer='word',ngram_range=(1,2),min_df=2,sublinear_tf=True),
                            LinearSVC(C=1,class_weight='balanced',random_state=42))
        model.fit(text.iloc[idx[train]],y[train])
        eligible=~account.isin(groups[train]).to_numpy()
        assert eligible[idx[test]].all()
        margins[k,eligible]=model.decision_function(text.iloc[np.flatnonzero(eligible)])
    available=np.isfinite(margins).sum(axis=0)
    assert np.isin(available,[1,5]).all() and (available[idx]==1).all()
    score[domain]=np.nanmean(margins,axis=0)
    fitted=score[domain]>0
    pred[domain,'Word SVM']=fitted
    folds[domain]=margins
    checks.append(dict(domain=domain,reference_n=len(idx),accuracy=np.mean(fitted[idx]==y),
                       true_positive=int(sum(fitted[idx]&y)),false_positive=int(sum(fitted[idx]&~y)),
                       false_negative=int(sum(~fitted[idx]&y)),one_model=int(sum(available==1)),
                       five_models=int(sum(available==5))))
assert sum(pred['Economic','Literal'])==13312 and sum(pred['Environmental','Literal'])==8607
assert [x['true_positive'] for x in checks]==[245,92]
assert [x['false_positive'] for x in checks]==[48,13]

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import cohen_kappa_score
import hashlib
def save(name, value):
    pd.DataFrame(value).to_csv(out/(name+'.csv'),index=False)
def model(kind):
    ngrams=(1,2) if kind=='word' else (2,5)
    return make_pipeline(TfidfVectorizer(analyzer=kind,ngram_range=ngrams,min_df=2,sublinear_tf=True),
                         LinearSVC(C=1,class_weight='balanced',random_state=42))
def summary(y,p):
    tp,fp,fn,tn=[np.sum((y==a)&(p==b),axis=-1) for a,b in [(1,1),(0,1),(1,0),(0,0)]]
    with np.errstate(divide='ignore',invalid='ignore'):
        recall=tp/(tp+fn)
        ans=dict(tp=tp,fp=fp,fn=fn,tn=tn,accuracy=(tp+tn)/(tp+fp+fn+tn),
                 precision=tp/(tp+fp),recall=recall,f1=2*tp/(2*tp+fn+fp),balanced_accuracy=(recall+tn/(tn+fp))/2)
    return ans
gold=pd.read_excel(src/'AI_Society_Final_500_Human_Gold_Standard.xlsx').set_index('Sample_ID')
semantic=pd.read_csv(src/'Semantic_Final_Labels.csv').set_index('شناسه').loc[gold.index]
linked=pd.read_csv(src/'Semantic_Linked_Analysis.csv')
sref=semantic.loc[reference.Sample_ID,'حوزه ریسک'].reset_index(drop=True)
orig=gold['برچسب مرجع نهایی']
sem=semantic['حوزه ریسک']
pd.crosstab(orig.rename('original'),sem.rename('semantic')).to_csv(out/'reference_transition.csv')
rng=np.random.default_rng(20261209)
frozen_scores={}
metrics=[]; refits=[]; pcc_month=[]; pcc_diag=[]; leakage=[]; features=[]; agreement=[]
feature_names=['نوع بیان','ابهام معنایی','وابستگی به بافت','استعاره','عبارت چندکلمه‌ای','تنوع نوشتاری']
r1,r2=[pd.read_excel(src/f'Semantic_Annotator_1 ({n}).xlsx').set_index('شناسه').loc[gold.index] for n in (1,2)]
def add_agreement(name,x,y):
    agreement.append(dict(reference=name,n=len(x),agreement=float(np.mean(x==y)),kappa=cohen_kappa_score(x,y)))
add_agreement('Original independent raters',gold.Coder_1,gold.Coder_2)
add_agreement('Semantic independent raters',r1['حوزه ریسک'],r2['حوزه ریسک'])
add_agreement('Original versus semantic adjudicated',orig,sem)
similarity_text=TfidfVectorizer(analyzer='char',ngram_range=(3,5)).fit_transform(text.iloc[idx])
sim=cosine_similarity(similarity_text)
for domain,label,dictionary in [('Economic','اقتصادی',rows[10:]),('Environmental','محیط‌زیستی',rows[1:10])]:
    y=reference['برچسب مرجع نهایی'].isin([label,'هر دو']).to_numpy(dtype=int)
    terms=[norm(term) for r in dictionary for term in r.cells[2].text.split('،')]
    regex='|'.join(map(re.escape,terms))
    flags={'literal':pred[domain,'Literal'][idx].astype(int),
           'boundary':text.iloc[idx].str.contains(r'(?<!\w)(?:'+regex+r')(?!\w)').to_numpy(dtype=int),
           'archived_linked':linked[linked.Domain==domain].set_index('ID').loc[reference.Sample_ID,'Joined prediction'].to_numpy(dtype=int),
           'word_svm':pred[domain,'Word SVM'][idx].astype(int)}
    char=np.empty(len(y),int)
    prob=np.full_like(folds[domain],np.nan)
    oof=np.full(len(y),np.nan)
    fold_ids=np.empty(len(y),int)
    for k,(tr,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(idx,y,groups)):
        assert not set(groups[tr])&set(groups[te])
        char[te]=model('char').fit(text.iloc[idx[tr]],y[tr]).predict(text.iloc[idx[te]])
        near=(sim[np.ix_(te,tr)]>=.90).any(axis=1)
        leakage.append(dict(domain=domain,fold=k+1,test_n=len(te),cross_fold_near_duplicate_test_posts=int(sum(near))))
        fold_ids[te]=k
        inner=np.empty(len(tr))
        for tr2,te2 in StratifiedGroupKFold(4,shuffle=True,random_state=400+k).split(idx[tr],y[tr],groups[tr]):
            sub=model('word').fit(text.iloc[idx[tr[tr2]]],y[tr[tr2]])
            inner[te2]=sub.decision_function(text.iloc[idx[tr[te2]]])
        calibrator=LogisticRegression().fit(inner[:,None],y[tr])
        accessible=np.isfinite(folds[domain][k])
        prob[k,accessible]=calibrator.predict_proba(folds[domain][k,accessible,None])[:,1]
        oof[te]=prob[k,idx[te]]
    assert np.isfinite(oof).all()
    flags['character_svm']=char
    flags['pcc_probability_at_0.5']=(oof>=.5).astype(int)
    # Compare identical posts for both targets; report the 498-label original benchmark separately.
    common=sref.ne('نامشخص').to_numpy()
    scores=[('original_498',np.ones(len(y),bool),y),
            ('original_common',common,y),
            ('semantic_common',common,sref.isin([label,'هر دو']).to_numpy(dtype=int))]
    for ref,mask,yy in scores:
        code=pd.factorize(groups[mask])[0]
        counts=rng.poisson(1,(2000,code.max()+1))[:,code]
        for name,f in flags.items():
            a=summary(yy[mask],f[mask])
            weights=counts
            for key,sel in [('tp',(yy[mask]==1)&(f[mask]==1)),('fp',(yy[mask]==0)&(f[mask]==1)),
                            ('fn',(yy[mask]==1)&(f[mask]==0)),('tn',(yy[mask]==0)&(f[mask]==0))]:
                a[key]=int(a[key])
            tp,fp,fn,tn=[weights@((yy[mask]==x)&(f[mask]==z)).astype(int) for x,z in [(1,1),(0,1),(1,0),(0,0)]]
            b={'accuracy':(tp+tn)/(tp+fp+fn+tn),'precision':tp/(tp+fp),'recall':tp/(tp+fn),
               'f1':2*tp/(2*tp+fn+fp),'balanced_accuracy':(tp/(tp+fn)+tn/(tn+fp))/2}
            for k,v in b.items():a[k+'_lo'],a[k+'_hi']=np.nanquantile(v,[.025,.975])
            metrics.append(dict(reference=ref,domain=domain,method=name,n=int(sum(mask)),**a))
    for estimator,values in [('literal',flags['literal']),('svm_classify_count',flags['word_svm']),('nested_pcc',oof)]:
        error=[abs(values[fold_ids==k].mean()-y[fold_ids==k].mean()) for k in range(5)]
        pcc_diag.append(dict(domain=domain,method=estimator,n=len(y),human_share=y.mean(),estimated_share=values.mean(),
                             fold_mean_absolute_error=np.mean(error),brier=brier_score_loss(y,values)))
    calibrated=np.nanmean(prob,axis=0)
    fixed_matched=np.zeros(len(text),bool)
    fixed_matched[np.argsort(-score[domain],kind='stable')[:int(sum(pred[domain,'Literal']))]]=True
    frozen_scores[domain]=(folds[domain],calibrated,fixed_matched)
    for m in range(1,12):
        mask=month==m
        pcc_month.append(dict(domain=domain,month=m,n=sum(mask),pcc_share=np.nanmean(prob,axis=0)[mask].mean()))
    for seed in range(43,63):
        values=np.full((5,len(text)),np.nan)
        for k,(tr,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(idx,y,groups)):
            fit=model('word').fit(text.iloc[idx[tr]],y[tr])
            accessible=~account.isin(groups[tr]).to_numpy()
            values[k,accessible]=fit.decision_function(text.iloc[np.flatnonzero(accessible)])
        mscore=np.nanmean(values,axis=0)
        hard=mscore>0
        target=int(sum(pred[domain,'Literal']))
        matched=np.zeros(len(text),bool)
        matched[np.argsort(-mscore,kind='stable')[:target]]=True
        for rule,f in [('default',hard),('matched',matched)]:
            v=np.array([f[month==m].mean() for m in range(1,12)])
            refits.append(dict(domain=domain,seed=seed,rule=rule,positive_n=sum(f),cv=v.std()/v.mean()))
    for name in feature_names:
        col=f'{name} - {label}'
        if col not in semantic.columns:continue
        x,y1=r1[col],r2[col]
        def applicable(a):
            if name=='نوع بیان':return a.isin(['مستقیم','غیرمستقیم','هر دو'])
            return a.isin(['بله','خیر'])
        agreed=applicable(x)&applicable(y1)
        positive=semantic[col].isin(['غیرمستقیم','هر دو'] if name=='نوع بیان' else ['بله'])
        features.append(dict(domain=domain,feature=name,final_applicable=sum(applicable(semantic[col])),
                             final_feature_positive=sum(positive),joint_applicable=sum(agreed),
                             agreement_joint=round(float(np.mean(x[agreed]==y1[agreed])),5),
                             kappa_joint=cohen_kappa_score(x[agreed],y1[agreed])))
frame=pd.DataFrame(metrics)
frame['rank_balanced_accuracy']=frame.groupby(['reference','domain']).balanced_accuracy.rank(ascending=False,method='min').astype(int)
save('benchmark_dual_reference',frame)
for n,v in [('refit_by_seed',refits),('pcc_monthly',pcc_month),('pcc_internal_validation',pcc_diag),
            ('near_duplicate_diagnostic',leakage),('feature_coding_audit',features),('human_agreement',agreement)]:
    save(n,v)
assert len(features)==12
x=pd.DataFrame(refits).pivot(index=['seed','rule'],columns='domain',values='cv')
x['gap']=x.Economic-x.Environmental
x.reset_index().to_csv(out/'refit_contrasts.csv',index=False)
# Freeze a blinded, private probability sample of previously unseen accounts.
# Uniform selection within month implies design weights N_m/n_m for aggregate rates.
if len(sys.argv)>3:
    private=Path(sys.argv[3])
    private.mkdir(parents=True,exist_ok=True)
    mask=~account.isin(groups).to_numpy()
    rng=np.random.default_rng(20261209)
    sample=[]
    for m in range(1,12):
        pool=np.flatnonzero(mask&(month==m)&corpus.Username.notna().to_numpy())
        selected=rng.choice(pool,min(150,len(pool)),replace=False)
        sample.extend((i,m,len(pool),len(selected)) for i in selected)
    key=pd.DataFrame(sample,columns=['source_row','month','eligible_month_n','sample_month_n'])
    key['blind_id']=[hashlib.sha256(f'supervisor20261209-{i}'.encode()).hexdigest()[:14] for i in key.source_row]
    key['weight']=key.eligible_month_n/key.sample_month_n
    ii=key.source_row.to_numpy()
    for d,(margins,probability,matched) in frozen_scores.items():
        assert np.isfinite(margins[:,ii]).all()
        prefix=d.lower()
        key[prefix+'_literal']=pred[d,'Literal'][ii]
        key[prefix+'_ensemble_margin']=score[d][ii]
        key[prefix+'_default']=pred[d,'Word SVM'][ii]
        key[prefix+'_matched']=matched[ii]
        key[prefix+'_pcc_probability']=probability[ii]
    key['source_row']+=2
    key.to_csv(private/'restricted_sampling_key.csv',index=False)
    frame=pd.DataFrame({'blind_id':key.blind_id,'text':corpus['Original Text'].iloc[key.source_row-2].reset_index(drop=True),
                        'economic_0_1_uncertain':'','environmental_0_1_uncertain':''})
    frame.sample(frac=1,random_state=20261209).to_excel(private/'blind_annotation_template.xlsx',index=False)
