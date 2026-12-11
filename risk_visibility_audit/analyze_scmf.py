"""Run: python analyze_scmf.py INPUT_DIRECTORY OUTPUT_DIRECTORY"""
from pathlib import Path
from collections import Counter
from hashlib import sha256
import re
import sys
import warnings
import numpy as np
import pandas as pd
from docx import Document
from scipy.stats import fisher_exact, binomtest
from scipy.stats.contingency import odds_ratio
from sklearn.metrics import cohen_kappa_score, accuracy_score, f1_score, adjusted_rand_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

src, out = map(Path, sys.argv[1:3])
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(20261205)
tables = {}
def save(name, rows):
    tables[name] = pd.DataFrame(rows)
    tables[name].to_csv(out / f'{name}.csv', index=False)

def excel(name, sheet=0):
    return pd.read_excel(src / (name + '.xlsx'), sheet_name=sheet)

NORMALIZATION=str.maketrans({'ي':'ی','ى':'ی','ك':'ک','‌':' ','ـ':''})

def norm(text):
    return ' '.join(str(text).translate(NORMALIZATION).split())

def interval(values):
    return np.quantile(values, [.025,.975])

def paired(y, a, b):
    wins = sum((y != a) & (y == b))
    losses = sum((y == a) & (y != b))
    effect = (b == y).astype(int) - (a == y).astype(int)
    boot = rng.choice(effect, size=(4000,len(effect)), replace=True).mean(axis=1)
    lo,hi = interval(boot)
    return dict(n=len(y), first_correct=int(sum(a==y)), second_correct=int(sum(b==y)),
                gains=wins,losses=losses,accuracy_delta=effect.mean(),lo=lo,hi=hi,
                p=binomtest(wins,wins+losses).pvalue if wins+losses else 1.)

def multipletests(p, method):
    p = np.asarray(p)
    order = np.argsort(p)
    ranks = np.arange(1, len(p)+1)
    if method == "holm":
        adjusted = np.maximum.accumulate(p[order]*(len(p)-ranks+1))
    else:
        adjusted = np.minimum.accumulate((p[order]*len(p)/ranks)[::-1])[::-1]
    return None,np.minimum(1,adjusted)[np.argsort(order)]

def adjust(rows, method):
    valid = [r for r in rows if pd.notna(r['p'])]
    if valid:
        for r,q in zip(valid,multipletests([r['p'] for r in valid],method=method)[1]):
            r['adjusted_p'] = q

def binary(y,p):
    tp,fp,fn,tn = [int(sum((y==a)&(p==b))) for a,b in [(1,1),(0,1),(1,0),(0,0)]]
    ci = binomtest(tp,tp+fn).proportion_ci(method='wilson')
    pci = binomtest(tp,tp+fp).proportion_ci(method='wilson')
    return dict(n=len(y),tp=tp,fp=fp,fn=fn,tn=tn,accuracy=(tp+tn)/len(y),
                precision=tp/(tp+fp),precision_low=pci.low,precision_high=pci.high,
                recall=tp/(tp+fn),recall_low=ci.low,recall_high=ci.high,
                f1=2*tp/(2*tp+fp+fn))

def fisher(a,b,c,d):
    x = [[a,b],[c,d]]
    if min(a+b,c+d,a+c,b+d)==0:
        return dict(odds_ratio=np.nan,or_low=np.nan,or_high=np.nan,p=np.nan)
    ci=odds_ratio(x).confidence_interval()
    return dict(odds_ratio=fisher_exact(x).statistic,or_low=ci.low,or_high=ci.high,p=fisher_exact(x).pvalue)

domains={'Economic':'اقتصادی','Environmental':'محیط‌زیستی'}
features={'Expression':'نوع بیان','Ambiguity':'ابهام معنایی','Context':'وابستگی به بافت','Metaphor':'استعاره','Multiword':'عبارت چندکلمه‌ای','Variation':'تنوع نوشتاری'}
gold=excel('AI_Society_Final_500_Human_Gold_Standard').set_index('Sample_ID')
final=pd.read_csv(src/'Semantic_Final_Labels.csv').set_index('شناسه').loc[gold.index]
linked=pd.read_csv(src/'Semantic_Linked_Analysis.csv')
r1,r2=[excel(f'Semantic_Annotator_1 ({i})').set_index('شناسه').loc[gold.index] for i in (1,2)]
adj=excel('Semantic_Adjudication_Completed','Adjudication')
assert gold.index.is_unique and not linked.duplicated(['ID','Domain']).any()
assert (final['متن اصلی'].map(norm)==gold['متن توییت'].map(norm)).all()
def agree(stage,feature,a,b):
    a,b=np.asarray(a),np.asarray(b)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        k=cohen_kappa_score(a,b) if len(a) else np.nan
    return dict(stage=stage,feature=feature,n=len(a),agreement=np.mean(a==b) if len(a) else np.nan,kappa=k)
agreement=[agree('original human domain','domain',gold.Coder_1,gold.Coder_2)]
validation=[]
for col in ['حوزه ریسک']+[f'{v} - {d}' for d in domains.values() for v in features.values()]:
    a,b=r1[col].fillna('MISSING'),r2[col].fillna('MISSING')
    agreement.append(agree('semantic initial all',col,a,b))
    if col!='حوزه ریسک':
        m=~a.isin(['قابل اعمال نیست','MISSING']) & ~b.isin(['قابل اعمال نیست','MISSING'])
        agreement.append(agree('semantic initial jointly applicable',col,a[m],b[m]))
    decisions=adj[adj['متغیر']==col].set_index('شناسه')['تصمیم نهایی داور']
    expected=decisions.reindex(a.index).fillna(a)
    validation.append(dict(field=col,initial_disagreements=sum(a!=b),decisions=len(decisions),
                           final_differences=sum(expected!=final[col]),adjudication_changes_to_rater1=sum(a!=final[col])))
save('annotation_reliability',agreement)
save('adjudication_audit',validation)
save('domain_label_transitions',pd.crosstab(gold['برچسب مرجع نهایی'],final['حوزه ریسک']).reset_index())
doc=Document(src/'AI_Society_Revised_Supplement(1).docx')
rows=next(t.rows for t in doc.tables if t.cell(0,2).text=='Persian Keywords')
terms={d:[norm(term) for r in rs for term in r.cells[2].text.split('،')] for d,rs in zip(domains,[list(rows)[10:],list(rows)[1:10]])}
assert [len(terms[d]) for d in domains]==[61,49]
def predict(text, domain, boundary=False):
    pattern='|'.join(map(re.escape,terms[domain]))
    if boundary:
        pattern=r'(?<!\w)(?:'+pattern+r')(?!\w)'
    return text.str.contains(pattern,regex=True).astype(int).to_numpy()

corpus=excel('tweets_cleaned_final_matched')
text=gold['متن توییت'].map(norm)
source_key=corpus['Original Text'].map(norm)
keys=source_key[~source_key.duplicated(keep=False)]
source_rows=text.map(pd.Series(keys.index,index=keys))
accounts=source_rows.map(corpus['Username'])
groups=accounts.fillna(text)
ref=gold['برچسب مرجع نهایی']
known=ref!='نامشخص'
g=gold.loc[known]
methods={}
metrics,test_rows,scmf,composite,links,subgroups=[],[],[],[],[],[]
scmf_predictions={}
for d,d_fa in domains.items():
    z=linked[linked.Domain==d].set_index('ID').loc[gold.index]
    assert (z['Adjudicated domain']==final['حوزه ریسک']).all()
    original=ref.isin([d_fa,'هر دو']).to_numpy().astype(int)
    y=original[known]
    sem_known=final['حوزه ریسک']!='نامشخص'
    sem=final['حوزه ریسک'].isin([d_fa,'هر دو']).to_numpy().astype(int)
    links.append(dict(domain=d,original_prediction_differences=sum(predict(text,d)!=z['Original prediction']),
                      joined_prediction_differences=sum(predict(text,d)!=z['Joined prediction']),
                      original_reference_differences=sum(y!=z.loc[known,'Original human binary']),
                      semantic_positive=sum(sem),eligible=int(z.Eligible.sum()),
                      original_positive=sum(y),reference_intersection=sum((original==1)&(sem==1))))
    out_preds={}
    split=StratifiedGroupKFold(5,shuffle=True,random_state=42)
    for name, analyzer, ngrams in [('word_svm','word',(1,2)),('char_svm','char',(2,5))]:
        p=np.full(len(y),-1)
        for train,test in split.split(text[known],y,groups[known]):
            model=make_pipeline(TfidfVectorizer(analyzer=analyzer,ngram_range=ngrams,min_df=2,sublinear_tf=True),
                                LinearSVC(C=1,class_weight='balanced',random_state=42))
            model.fit(text[known].iloc[train],y[train])
            p[test]=model.predict(text[known].iloc[test])
        assert min(p)>=0
        out_preds[name]=p
    all_dict={'literal':predict(text,d),'boundary':predict(text,d,True),'archived_joined':z['Joined prediction'].to_numpy()}
    methods[d]={**{k:v[known] for k,v in all_dict.items()},**out_preds}
    sensitivity={'original_known':known,'semantic_known':sem_known}
    for label, mask in sensitivity.items():
        target=original if label=='original_known' else sem
        for k,v in all_dict.items():
            metrics.append(dict(reference=label,domain=d,method=k,**binary(target[mask],v[mask])))
    for k,p in out_preds.items():
        metrics.append(dict(reference='original_known',domain=d,method=k,**binary(y,p)))
    for k,p in methods[d].items():
        if k!='literal':
            record = paired(y,methods[d]['literal'],p)
            gains = (p==y).astype(int)-(methods[d]['literal']==y).astype(int)
            by_account = pd.Series(gains,index=groups[known]).groupby(level=0).sum().to_numpy()
            active = by_account[by_account!=0]
            clustered = np.abs(rng.choice([-1,1],size=(20000,len(active)))@active)
            record['account_signflip_p'] = (1+sum(clustered>=abs(sum(active))))/20001
            test_rows.append(dict(domain=d,against='literal',method=k,**record))
    for label,subset in [('archived_eligible',z.Eligible.to_numpy()==1),('all_semantic_positive',sem==1)]:
        for method in ['literal','boundary','archived_joined','word_svm','char_svm']:
            if method in all_dict:
                pred=all_dict[method]
                active=subset
            else:
                pred=np.full(len(z),-1)
                pred[known]=out_preds[method]
                active=subset & known.to_numpy()
            block=[]
            flag_count=np.zeros(len(z),int)
            observed_count=np.zeros(len(z),int)
            for f,f_fa in features.items():
                col=f'{f_fa} - {d_fa}'
                vals=final[col].to_numpy()
                assert (vals==z[f].to_numpy()).all()
                flag=np.isin(vals,['غیرمستقیم','هر دو'] if f=='Expression' else ['بله'])
                baseline=np.isin(vals,['مستقیم'] if f=='Expression' else ['خیر'])
                flag_count+=flag
                observed_count+=flag|baseline
                a,b,c,e=[int(sum(active & mask & (pred==value))) for mask,value in [(flag,0),(flag,1),(baseline,0),(baseline,1)]]
                block.append(dict(domain=d,cohort=label,method=method,feature=f,positive_fn=a,positive_tp=b,
                                  negative_fn=c,negative_tp=e,excluded=int(sum(active))-a-b-c-e,
                                  **fisher(a,b,c,e)))
            scmf+=block
            # Prespecified coding for this exploratory reanalysis: any flag among six observed features.
            m=active & (observed_count==6)
            a,b,c,e=[int(sum(m & ((flag_count>0)==group) & (pred==value))) for group,value in [(True,0),(True,1),(False,0),(False,1)]]
            composite.append(dict(domain=d,cohort=label,method=method,positive_fn=a,positive_tp=b,
                                  negative_fn=c,negative_tp=e,excluded=int(sum(active))-a-b-c-e,**fisher(a,b,c,e)))
    for f in ['Ambiguity','Metaphor']:
        col=f'{features[f]} - {d_fa}'
        for val in final[col].unique():
            m=(sem==0)&sem_known.to_numpy() & (final[col].to_numpy()==val)
            for k,v in all_dict.items():
                subgroups.append(dict(domain=d,feature=f,code=val,method=k,n=sum(m),false_positives=sum(v[m])))
adjust(test_rows,'holm')
account_adjusted=multipletests([r['account_signflip_p'] for r in test_rows],method='holm')[1]
for r,q in zip(test_rows,account_adjusted):
    r['account_signflip_holm']=q
# Correct across all estimable feature tests, with the archived family also reported separately.
adjust(scmf,'fdr_bh')
archive=[r.copy() for r in scmf if r['cohort']=='archived_eligible' and r['method']=='archived_joined']
for r in archive:
    r['p_archive']=r['p'] if pd.notna(r['p']) else 1.
for r,q in zip(archive,multipletests([r['p_archive'] for r in archive],method='fdr_bh')[1]):
    r['archive_q']=q
historical=pd.read_csv(src/'Semantic_Exploratory_Tests.csv')
archive_audit=[]
for r in archive:
    col=f"{features[r['feature']]} - {domains[r['domain']]}"
    h=historical[(historical.Domain==r['domain'])&(historical.Feature==col)].iloc[0]
    archive_audit.append(dict(domain=r['domain'],feature=r['feature'],counts_match=all(h[k]==r[k.lower().replace(' ','_')] for k in ['Positive FN','Positive TP','Negative FN','Negative TP']),
                              original_p=h['p'],recomputed_p=r['p_archive'],original_q=h['BH q'],recomputed_q=r['archive_q']))
adjust(composite,'fdr_bh')
save('scmf_exploratory_reproduction',archive_audit)
save('linkage_audit',links)
save('domain_metrics',metrics)
save('domain_paired',test_rows)
save('scmf_feature_tests',scmf)
save('scmf_composite_tests',composite)
save('scmf_false_positive_counts',subgroups)
save('analysis_sample', [dict(gold_rows=len(gold),unique_normalized_corpus_matches=source_rows.notna().sum(),
                            nonmissing_account_links=accounts.notna().sum(),group_count=groups.nunique(),
                            semantic_reference_agreement=(ref==final['حوزه ریسک']).mean(),
                            semantic_reference_kappa=cohen_kappa_score(ref,final['حوزه ریسک']))])

# Corpus temporal comparison, keeping paired domain flags together within each month.
dates=pd.to_datetime(corpus['Created At'],utc=True,format='%a %b %d %H:%M:%S %z %Y').dt.tz_localize(None)
edges=pd.to_datetime(['2024-03-20','2024-04-20','2024-05-21','2024-06-21','2024-07-22','2024-08-22','2024-09-22','2024-10-22','2024-11-21','2024-12-21','2025-01-20','2025-02-19'])
month=pd.cut(dates,edges,right=False,labels=range(1,12))
def cv(x,axis=0):
    return np.std(x,axis=axis)/np.mean(x,axis=axis)
monthly,temporal,loo=[],[],[]
for field in ['Original Text','Text']:
    t=corpus[field].map(norm)
    for m in ['literal','boundary']:
        a,b=[predict(t,d,m=='boundary') for d in domains]
        series=[]
        bs=[]
        for j in range(1,12):
            mask=month==j
            n=int(sum(mask))
            counts=np.bincount((2*a+b)[mask],minlength=4)
            p=np.array([a[mask].mean(),b[mask].mean()])
            series.append(p)
            sample=rng.multinomial(n,counts/n,size=4000)
            bs.append(np.column_stack([sample[:,2]+sample[:,3],sample[:,1]+sample[:,3]])/n)
            monthly.append(dict(field=field,method=m,month=j,n=n,economic=sum(a[mask]),environmental=sum(b[mask]),
                                both=counts[3],economic_rate=p[0],environmental_rate=p[1]))
        v=cv(series)
        boot=cv(bs)
        lo,hi=interval(boot[:,0]-boot[:,1])
        temporal.append(dict(field=field,method=m,n=len(a),in_window=int(month.notna().sum()),economic=int(sum(a)),environmental=int(sum(b)),
                             economic_cv=v[0],environmental_cv=v[1],delta=v[0]-v[1],conditional_lo=lo,conditional_hi=hi))
        for i in range(11):
            v=cv(np.delete(series,i,axis=0))
            loo.append(dict(field=field,method=m,omitted_month=i+1,economic_cv=v[0],environmental_cv=v[1],delta=v[0]-v[1]))
save('monthly_prevalence',monthly)
save('temporal_sensitivity',temporal)
save('temporal_leave_month_out',loo)

# Archived silver-label models. Exclude any shared test row used in either model's training/validation.
a=excel('AI_Society_All_Results','svm_validation_test_predictions')
b=excel('AI_Society_ParsBERT_All_Results','Validation_Test_Preds')
silver_stats,silver_pair,silver_classes=[],[],[]
from sklearn.metrics import classification_report
for method,pred in [('TFIDF_SVM',a),('BERT_ensemble',b.rename(columns={'human_label':'true_label','parsbert_label':'predicted_label'}))]:
    for (task,split_name),block in pred.groupby(['task','split']):
        y,p=block.true_label,block.predicted_label
        silver_stats.append(dict(method=method,task=task,split=split_name,n=len(block),accuracy=accuracy_score(y,p),macro_f1=f1_score(y,p,average='macro',zero_division=0),weighted_f1=f1_score(y,p,average='weighted',zero_division=0)))
        for cl, vals in classification_report(y,p,output_dict=True,zero_division=0).items():
            if isinstance(vals,dict):
                silver_classes.append(dict(method=method,task=task,split=split_name,label=cl,**vals))
for task in a.task.unique():
    x=a[(a.task==task)&(a.split=='test')]
    y=b[(b.task==task)&(b.split=='test')]
    z=x.merge(y,on='Sample_ID',validate='1:1')
    same=z.true_label==z.human_label
    z=z[same]
    silver_pair.append(dict(task=task,overlap_before_label_check=len(same),label_conflicts=int(sum(~same)),
                            **paired(z.true_label.to_numpy(),z.predicted_label.to_numpy(),z.parsbert_label.to_numpy())))
adjust(silver_pair,'holm')
save('silver_metrics',silver_stats)
save('silver_shared_test',silver_pair)
save('silver_class_metrics',silver_classes)
archive_wb='AI_Society_All_Results'
topics=excel(archive_wb,'all_tweet_topics').sort_values('Excel_Row')
assert len(topics)==len(corpus)
econ=predict(corpus['Original Text'].map(norm),'Economic')
env=predict(corpus['Original Text'].map(norm),'Environmental')
tab=pd.crosstab(topics.topic_id.fillna(-1).to_numpy(),np.array(['Neither','Environmental','Economic','Both'])[2*econ+env])
save('archived_nmf_domain_counts',tab.reset_index())
from sklearn.metrics import normalized_mutual_info_score
from scipy.stats import chi2_contingency
chi,p,df,_=chi2_contingency(tab)
n=tab.to_numpy().sum()
save('archived_nmf_domain_association',[dict(n=n,chi2=chi,df=df,nominal_p_display=('<1e-300' if p==0 else str(p)),cramers_v=np.sqrt(chi/(n*min(tab.shape[0]-1,tab.shape[1]-1))),
     nmi=normalized_mutual_info_score(topics.topic_id.fillna(-1),2*econ+env),unassigned=topics.topic_id.isna().sum())])
# Term-level error contributors. A unique trigger identifies dependence on one dictionary entry.
term_audit=[]
for d, label in domains.items():
    y=ref.isin([label,'هر دو']).to_numpy()[known]
    strings=text[known]
    flags=np.column_stack([strings.str.contains(re.escape(term),regex=True) for term in terms[d]])
    for i,term in enumerate(terms[d]):
        f=flags[:,i]
        only=f & (flags.sum(axis=1)==1)
        term_audit.append(dict(domain=d,term=term,tp=sum(f & (y==1)),fp=sum(f & (y==0)),
                               unique_tp=sum(only & (y==1)),unique_fp=sum(only & (y==0))))
save('dictionary_term_errors',term_audit)

# Fresh topic fits on the same tokenized documents and vocabulary.
import ast
from sklearn.decomposition import NMF, LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
def token_field(value):
    try:
        parsed=ast.literal_eval(str(value))
        if isinstance(parsed,list):
            return ' '.join(norm(x) for x in parsed)
    except (ValueError,SyntaxError):
        pass
    return norm(value)
token_text=corpus.Text.map(token_field)
valid=token_text.str.split().str.len()>=2
vectorizer=CountVectorizer(min_df=5,max_df=.85,max_features=12000)
counts=vectorizer.fit_transform(token_text[valid])
tfidf=TfidfTransformer(sublinear_tf=True).fit_transform(counts)
semantic_y=(2*econ+env)[valid]
vocabulary=vectorizer.get_feature_names_out()
topic_runs=[]
topic_terms=[]
assignments={}
for name,data in [('NMF',tfidf),('LDA',counts)]:
    for seed in [42,123]:
        model=(NMF(12,init='nndsvda',random_state=seed,max_iter=400) if name=='NMF'
               else LatentDirichletAllocation(12,random_state=seed,max_iter=12,learning_method='online',batch_size=256))
        weights=model.fit_transform(data)
        pred=weights.argmax(axis=1)
        assignments[(name,seed)]=pred
        saved=topics.topic_id.to_numpy()[valid]
        comparable=np.isfinite(saved)
        topic_runs.append(dict(method=name,seed=seed,n=len(pred),nmi_dictionary=normalized_mutual_info_score(semantic_y,pred),
                               ari_archived_nmf=adjusted_rand_score(saved[comparable],pred[comparable]),archive_overlap=sum(comparable),
                               topic_count=len(np.unique(pred))))
        for i,w in enumerate(model.components_):
            topic_terms.append(dict(method=name,seed=seed,topic=i,n=sum(pred==i),top_terms=' | '.join(vocabulary[np.argsort(w)[-12:][::-1]])))
for r in topic_runs:
    r['ari_other_seed']=adjusted_rand_score(assignments[(r['method'],42)],assignments[(r['method'],123)])
    r['ari_other_method_same_seed']=adjusted_rand_score(assignments[('NMF',r['seed'])],assignments[('LDA',r['seed'])])
save('topic_replication',topic_runs)
save('fresh_topic_keywords',topic_terms)

# Equal-size exclusive-domain lexical networks, 20 draws and three edge thresholds.
from itertools import combinations
lexical=[set(re.findall(r'[\u0621-\u063a\u0641-\u064a\u067e\u0686\u0698\u06a9\u06af\u06cc]{3,}',t)) for t in source_key]
network=[]
for d,mask in [('Economic',(econ==1)&(env==0)),('Environmental',(env==1)&(econ==0))]:
    for seed in range(20):
        idx=np.random.default_rng(seed).choice(np.flatnonzero(mask),4500,replace=False)
        docs=[lexical[i] for i in idx]
        df=Counter(w for ws in docs for w in ws)
        vocab={w for w,_ in sorted(df.items(),key=lambda x:(-x[1],x[0]))[:180]}
        edges=Counter(pair for ws in docs for pair in combinations(sorted(ws & vocab),2))
        for threshold in [3,5,10]:
            edge_count=sum(v>=threshold for v in edges.values())
            network.append(dict(domain=d,seed=seed,posts=len(idx),nodes=len(vocab),edge_threshold=threshold,
                                edges=edge_count,density=edge_count/(len(vocab)*(len(vocab)-1)/2),
                                mean_degree=2*edge_count/len(vocab)))
save('lexical_network_sensitivity',network)

inventory=[]
for path in sorted(src.iterdir()):
    if path.is_file():
        inventory.append(dict(file=path.name,bytes=path.stat().st_size,sha256=sha256(path.read_bytes()).hexdigest()))
save('input_manifest',inventory)
with pd.ExcelWriter(out/'SCMF_Results.xlsx') as writer:
    for k,v in tables.items():
        v.to_excel(writer,sheet_name=k[:31],index=False,freeze_panes=(1,0))
        sheet=writer.sheets[k[:31]]
        if hasattr(sheet,'autofilter'):
            sheet.autofilter(0,0,len(v),len(v.columns)-1)
plt.rcParams.update({'figure.dpi':145,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(8,4))
for d,c in [('economic','#245693'),('environmental','#bc5622')]:
    for m,ls in [('literal','-'),('boundary','--')]:
        frame=tables['monthly_prevalence'].query("field=='Original Text' and method==@m")
        ax.plot(frame.month,100*frame[d+'_rate'],ls,marker='o',color=c,label=f'{d.title()} · {m}')
ax.set(xlabel='Persian calendar month (1403)',ylabel='Matched posts (%)',xticks=range(1,12))
ax.legend(frameon=False,ncols=2)
fig.tight_layout()
fig.savefig(out/'temporal_prevalence.png')
fig.savefig(out/'temporal_prevalence.pdf')
plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(9,4),sharey=True)
for d,ax in zip(domains,axes):
    m=tables['domain_metrics'].query("reference=='original_known' and domain==@d")
    x=np.arange(len(m))
    ax.bar(x-.17,m.precision,.34,label='Precision',color='#245693')
    ax.bar(x+.17,m.recall,.34,label='Recall',color='#bc5622')
    ax.set(xticks=x,xticklabels=m.method.str.replace('_',' '),title=d,ylim=(0,1.05))
    ax.tick_params(axis='x',labelrotation=35)
axes[0].set_ylabel('Score')
axes[1].legend(frameon=False)
fig.tight_layout()
fig.savefig(out/'domain_benchmark.png')
fig.savefig(out/'domain_benchmark.pdf')
plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(9,4),sharey=True)
for d,ax in zip(domains,axes):
    s=pd.DataFrame(archive).query('domain==@d')
    x=np.arange(len(s))
    for col, shift, color, label in [('positive',-.16,'#bc5622','Feature present'),('negative',.16,'#245693','Feature absent')]:
        counts=s[col+'_fn']+s[col+'_tp']
        rates=s[col+'_fn']/counts
        ax.bar(x+shift,rates,.32,color=color,label=label)
        for position,rate,count in zip(x+shift,rates,counts):
            ax.text(position,(0 if np.isnan(rate) else rate)+.025,str(count),ha='center',fontsize=7)
    ax.set(xticks=x,xticklabels=s.feature,title=d,ylim=(0,1.12))
    ax.tick_params(axis='x',labelrotation=45)
axes[0].set_ylabel('False-negative proportion')
axes[1].legend(frameon=False,fontsize=8)
fig.tight_layout()
fig.savefig(out/'scmf_errors.png')
fig.savefig(out/'scmf_errors.pdf')
