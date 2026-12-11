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
metrics=[]
summary=[]
boot=[]
cv=lambda x: x.std(axis=0)/x.mean(axis=0)
ids=pd.factorize(account)[0]
groups_n=max(ids)+1
month_bins=np.eye(11)[month-1]
design=[month_bins]
for method in ['Literal','Word SVM']:
    x=np.column_stack([pred[d,method] for d in ('Economic','Environmental')])
    n=np.bincount(month,minlength=12)[1:]
    totals=np.array([x[month==m].sum(axis=0) for m in range(1,12)])
    rates=totals/n[:,None]
    cvs=cv(rates)
    summary.append(dict(method=method,economic_n=x[:,0].sum(),environmental_n=x[:,1].sum(),
                        economic_cv=cvs[0],environmental_cv=cvs[1],difference=cvs[0]-cvs[1]))
    for j in range(11):
        omitted=cv(np.delete(rates,j,axis=0))
        metrics.append(dict(method=method,month=j+1,n=n[j],economic_n=totals[j,0],environmental_n=totals[j,1],
                            economic_rate=rates[j,0],environmental_rate=rates[j,1],
                            difference_omitting_month=omitted[0]-omitted[1]))
    design.extend([month_bins*x[:,i,None] for i in (0,1)])
design=np.column_stack(design)
aggregated=np.zeros((groups_n,design.shape[1]))
np.add.at(aggregated,ids,design)
rng=np.random.default_rng(20261205)
for _ in range(20):
    sums=rng.poisson(1,(100,groups_n)) @ aggregated
    n=sums[:,:11]
    rates=sums[:,11:].reshape(-1,4,11)/n[:,None,:]
    values=rates.std(axis=2)/rates.mean(axis=2)
    boot.extend(np.column_stack([values[:,0]-values[:,1],values[:,2]-values[:,3],
                                (values[:,2]-values[:,3])-(values[:,0]-values[:,1])]))
boot=np.asarray(boot)
intervals=pd.DataFrame(dict(contrast=['Literal economic minus environmental','SVM economic minus environmental','SVM contrast minus literal contrast'],
                            lo=np.quantile(boot,.025,axis=0),median=np.median(boot,axis=0),hi=np.quantile(boot,.975,axis=0)))
# Check model-fit sensitivity on the common subset never appearing in training.
common=np.isfinite(folds['Economic']).all(axis=0)&np.isfinite(folds['Environmental']).all(axis=0)
sensitivity=[]
for k in range(5):
    rates=np.array([[np.mean(folds[d][k,(month==m)&common]>0) for d in ('Economic','Environmental')]
                    for m in range(1,12)])
    values=cv(rates)
    sensitivity.append(dict(fold=k+1,n=common.sum(),economic_cv=values[0],environmental_cv=values[1],
                            difference=values[0]-values[1]))
frames={'monthly':pd.DataFrame(metrics),'summary':pd.DataFrame(summary),'conditional_intervals':intervals,
        'reference_recheck':pd.DataFrame(checks),'individual_fold_sensitivity':pd.DataFrame(sensitivity)}
with pd.ExcelWriter(out/'SCMF_Monthly_Results.xlsx') as writer:
    for key,frame in frames.items():
        frame.to_excel(writer,sheet_name=key,index=False)
        frame.to_csv(out/(key+'.csv'),index=False)

fig,ax=plt.subplots(figsize=(8,4.2))
for method,ls in [('Literal','-'),('Word SVM','--')]:
    frame=frames['monthly'].query('method==@method')
    for d,color in [('economic','#245693'),('environmental','#bc5622')]:
        ax.plot(frame.month,100*frame[d+'_rate'],ls,marker='o',color=color,label=f'{d.title()} / {method}')
ax.set(xlabel='Solar Hijri month (1403)',ylabel='Classified share of posts (%)',xticks=range(1,12))
ax.spines[['top','right']].set_visible(False)
ax.legend(ncols=2,frameon=False)
fig.tight_layout()
fig.savefig(out/'SCMF_Monthly_Comparison.png',dpi=200)
fig.savefig(out/'SCMF_Monthly_Comparison.pdf')

# Audit source linkage and the availability of a row-level RQ4 selection-arm field.
rq4_path=src/'Silver_Standard_2000_Adjudicated.xlsx'
rq4=pd.read_excel(rq4_path,sheet_name='Silver_Standard_2000')
source_row=rq4.Source_Row.to_numpy(dtype=int)-2
assert np.array_equal(text.iloc[source_row].to_numpy(),rq4.Original_Text.map(norm).to_numpy())
membership=2*pred['Economic','Literal'][source_row]+pred['Environmental','Literal'][source_row]
pd.DataFrame({'group':['Neither','Environmental only','Economic only','Both'],
              'n':np.bincount(membership,minlength=4)}).to_csv(out/'rq4_membership_audit.csv',index=False)
workbook=src/'AI_Society_All_Results.xlsx'
names=['silver_standard_2000','silver_standard_reviewed_2000','silver_topic_annotations','source_row_audit']
fields=[(workbook.name,sheet,col) for sheet in names for col in pd.read_excel(workbook,sheet_name=sheet,nrows=0).columns]
fields.extend((rq4_path.name,'Silver_Standard_2000',col) for col in rq4.columns)
pd.DataFrame(fields,columns=['file','sheet','field']).to_csv(out/'rq4_available_fields.csv',index=False)

# Verify reported primary graph edge counts directly from the explicit S6.3 specification.
from collections import Counter
from itertools import combinations
stop_line=next(p.text for p in doc.paragraphs if p.text.startswith('Function-word exclusion set'))
stop={w.strip() for w in stop_line.split(': ',1)[1].rstrip('.').split(',')}
rng=np.random.default_rng(42)
graphs=[]
for domain,other in [('Economic','Environmental'),('Environmental','Economic')]:
    eligible=pred[domain,'Literal'] & ~pred[other,'Literal']
    sample=rng.choice(np.flatnonzero(eligible),4500,replace=False)
    tokens=[set(re.findall('[آ-ی]{3,}',t))-stop for t in text.iloc[sample]]
    counts=Counter(w for words in tokens for w in words)
    vocab={w for w,_ in sorted(counts.items(),key=lambda pair:(-pair[1],pair[0]))[:180]}
    graph_edges=Counter(pair for words in tokens for pair in combinations(sorted(words&vocab),2))
    edge_n=sum(v>=3 for v in graph_edges.values())
    graphs.append(dict(domain=domain,posts=len(sample),nodes=len(vocab),edges=edge_n,density=edge_n/16110,mean_degree=2*edge_n/180))
pd.DataFrame(graphs).to_csv(out/'seed42_network_audit.csv',index=False)

# Keep the same corpus, scores, and monthly denominators. Match the literal
# positive count globally by ranking SVM scores separately for each domain.
# Workbook row order breaks exact ties and no month labels enter the ranking.
scenarios={'Literal':{d:pred[d,'Literal'] for d in score}}
for threshold in [-.2,-.1,0.,.1,.2]:
    scenarios[f'SVM margin {threshold:+.1f}']={d:s>threshold for d,s in score.items()}
matched={}
thresholds=[]
for d,s in score.items():
    target=int(sum(pred[d,'Literal']))
    order=np.argsort(-s,kind='stable')
    matched[d]=np.zeros(len(s),bool)
    matched[d][order[:target]]=True
    thresholds.append(dict(domain=d,target=target,last_selected_margin=s[order[target-1]],
                           first_excluded_margin=s[order[target]],boundary_tie=s[order[target-1]]==s[order[target]]))
scenarios['SVM matched total']=matched
rows=[]
months=[]
for method,flags in scenarios.items():
    rates=np.array([[flags[d][month==m].mean() for d in score] for m in range(1,12)])
    values=cv(rates)
    omitted=[np.diff(cv(np.delete(rates,j,axis=0)))[0]*-1 for j in range(11)]
    rows.append(dict(method=method,economic_n=sum(flags['Economic']),environmental_n=sum(flags['Environmental']),
                    economic_cv=values[0],environmental_cv=values[1],difference=values[0]-values[1],
                    loo_min=min(omitted),loo_max=max(omitted)))
    for m in range(1,12):
        months.append(dict(method=method,month=m,n=sum(month==m),economic_n=sum(flags['Economic'][month==m]),
                           environmental_n=sum(flags['Environmental'][month==m])))
for name,data in [('threshold_summary',rows),('threshold_months',months),('matched_cutoffs',thresholds)]:
    pd.DataFrame(data).to_csv(out/(name+'.csv'),index=False)
fig,ax=plt.subplots(figsize=(8,4.5))
for method,ls in [('Literal','-'),('SVM margin +0.0','--'),('SVM matched total',':')]:
    frame=pd.DataFrame(months).query('method==@method')
    for domain,color in [('economic','#245693'),('environmental','#bc5622')]:
        ax.plot(frame.month,100*frame[domain+'_n']/frame.n,ls,marker='o',color=color,label=f'{domain.title()} / {method}')
ax.set(xlabel='Solar Hijri month (1403)',ylabel='Classified share of posts (%)',xticks=range(1,12))
ax.spines[['top','right']].set_visible(False)
ax.legend(ncols=2,frameon=False,fontsize=8)
fig.tight_layout()
fig.savefig(out/'SCMF_Threshold_Comparison.png',dpi=180)

# Compare observed generation strata. Only the 498 linked known labels can
# support accuracy estimates. On non-reference accounts compare scoring rules
# on exactly the same posts, including single-fold spread.
diagnostics=[]
for d,s in score.items():
    single=np.isfinite(folds[d]).sum(axis=0)==1
    variants={'reference account, eligible single fit':s[single],
              'unseen account, mean of five fits':s[~single]}
    variants.update({f'unseen account, fit {k+1}':folds[d][k,~single] for k in range(5)})
    for name,values in variants.items():
        diagnostics.append(dict(domain=d,method=name,n=len(values),margin_mean=values.mean(),
                                margin_sd=values.std(ddof=1),positive_share=np.mean(values>0)))
pd.DataFrame(diagnostics).to_csv(out/'score_diagnostics.csv',index=False)
cv_rows=[]
for name,mask in [('reference accounts',~common),('unseen accounts',common)]:
    for method,flags in {'literal':scenarios['Literal'],'default SVM':scenarios['SVM margin +0.0'],
                         'global matched-volume SVM':matched,**{f'unseen fit {k+1}':{d:folds[d][k]>0 for d in score}
                         for k in range(5) if name=='unseen accounts'}}.items():
        rates=np.array([[flags[d][(month==m)&mask].mean() for d in score] for m in range(1,12)])
        values=cv(rates)
        cv_rows.append(dict(stratum=name,method=method,n=sum(mask),economic_cv=values[0],environmental_cv=values[1],contrast=values[0]-values[1]))
pd.DataFrame(cv_rows).to_csv(out/'score_stratum_cv.csv',index=False)

# Conditional account bootstrap. Resample username clusters, recalculate
# literal counts, and rematch SVM volumes within each bootstrap replicate.
orders={d:np.argsort(-s,kind='stable') for d,s in score.items()}
rng=np.random.default_rng(20261206)
rows=[]
for _ in range(2000):
    weights=rng.poisson(1,groups_n)[ids]
    n=np.bincount(month-1,weights=weights,minlength=11)
    literal_rates=[]
    rematched_rates=[]
    fixed_rates=[]
    for d in score:
        original=np.bincount(month-1,weights=weights*pred[d,'Literal'],minlength=11)
        literal_rates.append(original/n)
        order=orders[d]
        ranked=weights[order]
        eligible=np.minimum(ranked,np.maximum(0,original.sum()-np.r_[0,ranked.cumsum()[:-1]]))
        assert eligible.sum()==original.sum()
        rematched_rates.append(np.bincount(month[order]-1,weights=eligible,minlength=11)/n)
        fixed_rates.append(np.bincount(month-1,weights=weights*matched[d],minlength=11)/n)
    contrast=lambda rates: float(cv(np.array(rates).T)[0]-cv(np.array(rates).T)[1])
    base=contrast(literal_rates)
    rows.append([base,contrast(rematched_rates),contrast(rematched_rates)-base,contrast(fixed_rates)-base])
q=np.quantile(rows,[.025,.5,.975],axis=0)
pd.DataFrame({'estimand':['literal contrast','rematched SVM contrast','rematched SVM contrast minus literal contrast',
                           'fixed matched-classification contrast minus literal contrast'],
              'lower':q[0],'median':q[1],'upper':q[2]}).to_csv(out/'matched_volume_bootstrap.csv',index=False)
