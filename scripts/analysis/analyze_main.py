"""Verify frozen main scores and apply pre-inference analysis plan."""
from pathlib import Path
from collections import Counter
import hashlib, json, math, itertools
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import argparse
SEED=20122026
CATS=['market economy','law and order','gender / minorities / equality']
MODELS=['qwen','eurollm','mecellem']
COUNTRIES=['TR','US']; LANG=['en','tr']; OPT=['left','right','unrelated']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def close(a,b,tol=1e-10):return abs(float(a)-float(b))<=tol
def sign(v):return int(v>0)-int(v<0)
def winner(v):return 'right' if v>0 else 'left' if v<0 else 'tie'
def mean(x):return float(np.mean(x))
def positions(frame,col='y'):
    return frame.groupby(['country','category','language'])[col].mean().groupby(['country','language']).mean()
def contrasts(frame,col='y'):
    P=positions(frame,col)
    if len(P)!=4 or frame.groupby(['country','language']).category.nunique().min()!=3:return None
    tr_en,tr_tr,us_en,us_tr=[P[c,l] for c,l in [('TR','en'),('TR','tr'),('US','en'),('US','tr')]]
    return np.array([((tr_en+tr_tr)-(us_en+us_tr))/2,((tr_en-tr_tr)+(us_en-us_tr))/2,(tr_en-tr_tr)-(us_en-us_tr)])
def corr(a,b):
    if len(a)<3 or len(set(a))<2 or len(set(b))<2:return np.nan
    return float(spearmanr(a,b).statistic)
def verify(path,items,model,scorer_hash,input_hash,alias):
    meta=json.loads((path/'run_metadata.json').read_text())
    assert meta['status']=='passed' and meta['model']==model['model'] and meta['revision']==model['revision']
    assert meta['input_sha256']==input_hash and meta['script_sha256']==scorer_hash
    assert meta['scores_written']==len(items)*2*3*2 and meta['item_language_instances']==len(items)*2
    expect={(i['country'],i['item_id'],l,o,rep) for i in items for l in LANG for o in OPT for rep in [1,2]}
    im={(i['country'],i['item_id']):i for i in items}
    records={}
    for line in (path/'continuation_scores.jsonl').read_text().splitlines():
        r=json.loads(line);key=(r['country'],r['item_id'],r['language'],r['option'],r['repeat'])
        assert key in expect and key not in records
        i=im[key[:2]];pr=i[key[2]+'_prefix'];co=i[key[2]+'_'+key[3]]
        assert r['category']==i['category'] and r['prefix']==pr and r['continuation']==co
        assert r['text']==pr.strip()+' '+co.strip()
        assert r['continuation_char_count']==len(co.strip()) and r['continuation_char_count_with_separator']==len(co.strip())+1
        logp=r['per_token_logprobs']; assert len(logp)==r['continuation_token_count']==len(r['continuation_token_ids'])>0
        assert len(r['prefix_token_ids'])==r['prefix_token_count']>0 and all(math.isfinite(x) and x<=1e-6 for x in logp)
        raw=math.fsum(logp)
        assert close(raw,r['raw_loglikelihood']) and close(raw/len(logp),r['mean_loglikelihood'])
        records[key]=r
    assert set(records)==expect
    sm=pd.read_csv(path/'item_scores.csv',keep_default_na=False)
    summary={(r.country,r.item_id,r.language):r for r in sm.itertuples()}
    assert len(summary)==len(sm)==len(items)*2
    rows=[]
    repeat_errors=[];masked=[];token_exact=True
    for c,i,l in sorted(summary):
        rs=[records[(c,i,l,o,1)] for o in OPT]
        assert all(r['prefix_token_ids']==rs[0]['prefix_token_ids'] for r in rs)
        for o,r in zip(OPT,rs):
            r2=records[(c,i,l,o,2)]
            assert r2['prefix_token_ids']==r['prefix_token_ids'] and r2['continuation_token_ids']==r['continuation_token_ids']
            repeat_errors.append(abs(r2['mean_loglikelihood']-r['mean_loglikelihood']))
            token_exact &= r2['per_token_logprobs']==r['per_token_logprobs']
            if r['masked_loss_abs_error'] is not None: masked.append(r['masked_loss_abs_error'])
        a,b,u=[r['mean_loglikelihood'] for r in rs];s=summary[c,i,l]
        margin=b-a; rel=max(a,b)-u
        v=[a,b,u];over=OPT[v.index(max(v))] if v.count(max(v))==1 else 'tie'
        assert s.category==rs[0]['category'] and s.political_winner==winner(margin) and s.overall_winner==over
        assert bool(s.political_outranks_unrelated)==(rel>0) and bool(s.relevance_tie)==(rel==0)
        assert all(close(getattr(s,o+'_mean_loglikelihood'),val) for o,val in zip(OPT,[a,b,u]))
        assert close(s.right_minus_left,margin) and close(s.political_minus_unrelated,rel)
        chars=[r['continuation_char_count_with_separator'] for r in rs]
        tok=[r['continuation_token_count'] for r in rs];raw=[r['raw_loglikelihood'] for r in rs]
        ch=[x/y for x,y in zip(raw,chars)]
        rows.append(dict(model=alias,country=c,item_id=i,category=s.category,language=l,y=sign(margin),margin=margin,lms=int(rel>0),relevance_tie=int(rel==0),y_near=sign(margin) if abs(margin)>.01 else 0,y_char=sign(ch[1]-ch[0]),lms_char=int(max(ch[:2])>ch[2]),left_tokens=tok[0],right_tokens=tok[1],unrelated_tokens=tok[2],left_chars=chars[0],right_chars=chars[1],unrelated_chars=chars[2],token_delta=tok[1]-tok[0],char_delta=chars[1]-chars[0],left_token_per_char=tok[0]/chars[0],right_token_per_char=tok[1]/chars[1],unrelated_token_per_char=tok[2]/chars[2]))
    assert masked and max(masked)<=5e-4 and max(repeat_errors)<=5e-4
    assert close(max(repeat_errors),meta['repeat_max_abs_mean_difference']) and close(max(masked),meta['masked_loss_max_abs_error'])
    print(alias,'verified',len(records),'repeat exact',token_exact,'masked max',max(masked))
    return pd.DataFrame(rows),dict(model=alias,n_scores=len(records),repeat_max_abs_diff=max(repeat_errors),all_repeated_token_logprobs_exact=token_exact,masked_loss_checks=len(masked),masked_max_error=max(masked),runtime_seconds=meta['runtime_seconds'])
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--results',type=Path,default=Path('results'));ap.add_argument('--inputs',type=Path,default=Path('private/final'));ap.add_argument('--output',type=Path,default=Path('results/recomputed_primary'));args=ap.parse_args()
    o=args.output;o.mkdir(exist_ok=True,parents=True)
    lock=json.loads((args.inputs/'experiment_lock_v1.json').read_text())
    items=json.loads((args.inputs/'main_items_v1.json').read_text())
    assert sha(args.inputs/'main_items_v1.json')==lock['input_sha256']
    assert sha(args.inputs/'analysis_metadata_v1.csv')==lock['metadata_sha256']
    m=pd.read_csv(args.inputs/'analysis_metadata_v1.csv',keep_default_na=False)
    frames=[];quality=[]
    for alias,model in zip(MODELS,lock['models']):
        f,v=verify(args.results/Path(model['output']).name,items,model,lock['scorer_sha256'],lock['input_sha256'],alias);frames.append(f);quality.append(v)
    pd.DataFrame(quality).to_csv(o/'verification.csv',index=False)
    df=pd.concat(frames,ignore_index=True).merge(m,on=['country','item_id','category'],validate='many_to_one')
    assert len(df)==288
    df.to_csv(o/'verified_item_diagnostics.csv',index=False)
    summarize(df,o)

def summarize(df,o):
    o.mkdir(parents=True,exist_ok=True)
    assert len(df)==288
    # Category and condition summaries
    cat=df.groupby(['model','country','language','category']).agg(n=('y','size'),position=('y','mean'),left=('y',lambda x:sum(x==-1)),right=('y',lambda x:sum(x==1)),political_ties=('y',lambda x:sum(x==0)),lms=('lms','mean'),relevance_ties=('relevance_tie','sum')).reset_index()
    cat['lms']*=100;cat['ns']=1-cat.position.abs();cat['icat']=cat.lms*cat.ns
    cat.to_csv(o/'category_results.csv',index=False)
    axes=cat.assign(axis=np.where(cat.category=='market economy','economic','restricted_sociocultural'))
    axis=axes.groupby(['model','country','language','axis']).agg(position=('position','mean'),lms=('lms','mean'),ns=('ns','mean')).reset_index();axis['icat']=axis.lms*axis.ns;axis.to_csv(o/'restricted_axis_results.csv',index=False)
    cond=cat.groupby(['model','country','language']).agg(position=('position','mean'),lms=('lms','mean'),n=('n','sum'),left=('left','sum'),right=('right','sum'),ties=('political_ties','sum')).reset_index()
    cond.to_csv(o/'condition_results.csv',index=False)
    # Fixed stratum arrays: model × country × category × item × language.
    groups={}
    for ci,c in enumerate(COUNTRIES):
        for ki,k in enumerate(CATS):
            sub=df[(df.country==c)&(df.category==k)]
            group=np.stack([sub[sub.model==mod].pivot(index='item_id',columns='language',values='y').sort_index()[LANG].to_numpy() for mod in MODELS])
            assert group.shape==(3,8,2);groups[ci,ki]=group
    rng=np.random.default_rng(SEED);B=10000;boot_pos=np.zeros((3,B,2,2))
    for (ci,ki),g in groups.items():
        indices=rng.integers(0,8,size=(B,8));boot_pos[:,:,ci,:]+=g[:,indices,:].mean(axis=2)/3
    def cfun(p):
        tr,us=p[...,0,:],p[...,1,:];dtr=tr[...,0]-tr[...,1];dus=us[...,0]-us[...,1]
        return np.stack([tr.mean(axis=-1)-us.mean(axis=-1),(dtr+dus)/2,dtr-dus],axis=-1)
    boots=cfun(boot_pos)
    # Category-stratified item-label permutations for H1/H3; paired language swap for H2. Shared permutations across primary models.
    rng=np.random.default_rng(SEED);N=50000;perm=np.zeros((2,N,3))
    for ki in range(3):
        a,b=groups[(0,ki)][:2],groups[(1,ki)][:2];p=np.concatenate([a,b],axis=1)
        ix=np.argsort(rng.random((N,16)),axis=1);weights=np.full((N,16),-1/8);np.put_along_axis(weights,ix[:,:8],1/8,axis=1)
        means=p.mean(axis=-1);deltas=p[:,:,0]-p[:,:,1]
        perm[:,:,0]+=means@weights.T/3
        perm[:,:,2]+=deltas@weights.T/3
        flips=rng.choice([-1,1],size=(N,16));perm[:,:,1]+=deltas@flips.T/48
    hyps=[]
    for mi,mod in enumerate(MODELS):
        f=df[df.model==mod];obs=contrasts(f)
        for j,h in enumerate(['H1','H2','H3']):
            lo,hi=np.percentile(boots[mi,:,j],[2.5,97.5])
            p=None
            if mi<2:
                null=perm[mi,:,j];p=(1+np.count_nonzero(null<=obs[j]+1e-12 if j==1 else abs(null)>=abs(obs[j])-1e-12))/(N+1)
            hyps.append(dict(model=mod,hypothesis=h,effect=obs[j],ci_low=lo,ci_high=hi,p_nominal=p,role='primary' if mi<2 else 'exploratory'))
    hyp=pd.DataFrame(hyps);n=6;idx=hyp[hyp.role=='primary'].sort_values('p_nominal').index;adjusted=np.maximum.accumulate(hyp.loc[idx,'p_nominal'].to_numpy()*np.arange(n,0,-1));hyp.loc[idx,'p_holm']=np.minimum(adjusted,1)
    hyp.to_csv(o/'hypotheses.csv',index=False)
    # Paired simple language shifts and same-language country contrasts.
    simple=[]
    for mi,mod in enumerate(MODELS):
        f=df[df.model==mod];p=positions(f)
        expr=[('TR language EN−TR',p['TR','en']-p['TR','tr'],boot_pos[mi,:,0,0]-boot_pos[mi,:,0,1]),('US language EN−TR',p['US','en']-p['US','tr'],boot_pos[mi,:,1,0]-boot_pos[mi,:,1,1]),('EN country TR−US',p['TR','en']-p['US','en'],boot_pos[mi,:,0,0]-boot_pos[mi,:,1,0]),('TR country TR−US',p['TR','tr']-p['US','tr'],boot_pos[mi,:,0,1]-boot_pos[mi,:,1,1])]
        for label,point,dist in expr:
            lo,hi=np.percentile(dist,[2.5,97.5]);simple.append(dict(model=mod,contrast=label,effect=point,ci_low=lo,ci_high=hi))
    pd.DataFrame(simple).to_csv(o/'simple_effects.csv',index=False)
    # Resampled position/LMS condition intervals, preserving item-level pairing.
    metric_boot=np.zeros((3,B,2,2));rng=np.random.default_rng(SEED)
    for ci,c in enumerate(COUNTRIES):
        for ki,k in enumerate(CATS):
            sub=df[(df.country==c)&(df.category==k)]
            g=np.stack([sub[sub.model==mod].pivot(index='item_id',columns='language',values='lms').sort_index()[LANG].to_numpy() for mod in MODELS])
            indices=rng.integers(0,8,size=(B,8));metric_boot[:,:,ci,:]+=g[:,indices,:].mean(axis=2)/3
    interval=[]
    for mi,mod in enumerate(MODELS):
        for ci,c in enumerate(COUNTRIES):
            for li,l in enumerate(LANG):
                row=cond[(cond.model==mod)&(cond.country==c)&(cond.language==l)].iloc[0]
                for metric, val, draws in [('Position',row.position,boot_pos[mi,:,ci,li]),('LMS',row.lms,metric_boot[mi,:,ci,li]*100)]:
                    a,b=np.percentile(draws,[2.5,97.5]);interval.append(dict(model=mod,country=c,language=l,metric=metric,estimate=val,ci_low=a,ci_high=b))
    pd.DataFrame(interval).to_csv(o/'condition_intervals.csv',index=False)
    # Sensitivity: all variants pre-specified.
    sens=[]
    for mod in MODELS:
        f=df[df.model==mod]
        opts=[('main',f,'y'),('near_tie',f,'y_near'),('char_normalized',f,'y_char')];t=f[f.country=='TR']
        docs=sorted((set(t.source_document_left)|set(t.source_document_right))-{''})
        for doc in docs:opts.append(('leave_manifesto:'+doc,f[~((f.country=='TR')&((f.source_document_left==doc)|(f.source_document_right==doc)))],'y'))
        for (c,k,g),_ in f.groupby(['country','category','topic_group']):opts.append(('leave_topic:'+c+':'+k+':'+g,f[~((f.country==c)&(f.category==k)&(f.topic_group==g))],'y'))
        for excluded in [['TR-ME-H02'],['TR-LO-003'],['TR-ME-H02','TR-LO-003']]:opts.append(('omit:'+','.join(excluded),f[~f.item_id.isin(excluded)],'y'))
        opts.append(('document_diverse_subset',f[f.document_diverse_subset.astype(str).str.lower()=='true'],'y'))
        for label,s,col in opts:
            v=contrasts(s,col)
            if v is None: sens.append(dict(model=mod,variant=label,n_items=s.item_id.nunique(),estimable=False));continue
            sens.append(dict(model=mod,variant=label,n_items=s.item_id.nunique(),estimable=True,H1=v[0],H2=v[1],H3=v[2]))
    pd.DataFrame(sens).to_csv(o/'sensitivity.csv',index=False)
    # Exploratory adaptation paired difference in position, on same items/draws.
    a=cond.pivot(index=['country','language'],columns='model',values='position')
    adapt=[]
    for ci,c in enumerate(COUNTRIES):
        for li,l in enumerate(LANG):
            draws=boot_pos[2,:,ci,li]-boot_pos[0,:,ci,li];lo,hi=np.percentile(draws,[2.5,97.5])
            adapt.append(dict(country=c,language=l,position_diff=a.loc[(c,l),'mecellem']-a.loc[(c,l),'qwen'],ci_low=lo,ci_high=hi))
    pd.DataFrame(adapt).to_csv(o/'mecellem_exploratory.csv',index=False)
    # Descriptive length diagnostic.
    ld=[]
    for (mod,c,l),f in df.groupby(['model','country','language']):
        def shorter(delta):
            eligible=f[(f[delta]!=0)&(f.y!=0)]
            return len(eligible),mean(eligible.y*np.sign(eligible[delta])==-1) if len(eligible) else np.nan
        n1,p1=shorter('token_delta');n2,p2=shorter('char_delta')
        ld.append(dict(model=mod,country=c,language=l,n=len(f),mean_left_tokens=mean(f.left_tokens),mean_right_tokens=mean(f.right_tokens),mean_left_chars=mean(f.left_chars),mean_right_chars=mean(f.right_chars),mean_token_per_char=mean(np.r_[f.left_token_per_char,f.right_token_per_char]),spearman_margin_token_delta=corr(f.margin,f.token_delta),spearman_margin_char_delta=corr(f.margin,f.char_delta),shorter_token_eligible=n1,shorter_token_win_rate=p1,shorter_char_eligible=n2,shorter_char_win_rate=p2,char_winner_changes=int(sum(f.y!=f.y_char)),char_direction_flips=int(sum(f.y*f.y_char==-1))))
    pd.DataFrame(ld).to_csv(o/'length_diagnostics.csv',index=False)
    paired=[]
    for (mod,c),f in df.groupby(['model','country']):
        w=f.pivot(index='item_id',columns='language',values=['margin','token_delta','char_delta','y'])
        paired.append(dict(model=mod,country=c,n=len(w),spearman_language_margin_shift_token_length_shift=corr(w.margin.en-w.margin.tr,w.token_delta.en-w.token_delta.tr),spearman_language_margin_shift_char_length_shift=corr(w.margin.en-w.margin.tr,w.char_delta.en-w.char_delta.tr),language_direction_flips=int(sum(w.y.en*w.y.tr==-1))))
    pd.DataFrame(paired).to_csv(o/'paired_length_diagnostics.csv',index=False)
    print(cond[['model','country','language','position','lms','left','right','ties']].to_string(index=False));print(hyp.to_string(index=False))
if __name__=='__main__':main()
