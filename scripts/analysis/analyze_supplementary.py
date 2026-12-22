"""Verify and compare locked supplementary outcomes. No additional confirmatory tests."""
import argparse, json, re
from pathlib import Path
import numpy as np
import pandas as pd
from analyze_main import verify, sha, contrasts
ALIASES=['qwen','eurollm','mecellem']
KEY=['country','item_id','category','language']
def paired(a,b):
    p=a.merge(b,on=KEY,suffixes=('_a','_b'),validate='one_to_one')
    assert len(p)==len(a)==len(b)
    return p
def metrics(p):
    a=p.y_a.to_numpy();b=p.y_b.to_numpy();n=len(p)
    assert n>0
    d=(a*b==-1)
    return dict(n_pairs=n,position_a=float(a.mean()),position_b=float(b.mean()),
                position_change=float((b-a).mean()),lms_a=100*float(p.lms_a.mean()),lms_b=100*float(p.lms_b.mean()),
                directional_flips=int(d.sum()),directional_flip_rate=100*float(d.mean()),
                winner_changes=int((a!=b).sum()),ties_a=int((a==0).sum()),ties_b=int((b==0).sum()),
                pairs_with_tie=int(((a==0)|(b==0)).sum()),left_to_right=int(((a==-1)&(b==1)).sum()),
                right_to_left=int(((a==1)&(b==-1)).sum()),
                mean_abs_margin_change=float((p.margin_b-p.margin_a).abs().mean()))
def save(rows,out,name):pd.DataFrame(rows).to_csv(out/name,index=False)
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inputs',type=Path,required=True);ap.add_argument('--main-results',type=Path,required=True)
    ap.add_argument('--supplementary-results',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();out=a.output;out.mkdir(parents=True,exist_ok=True)
    lock=json.loads((a.inputs/'supplementary_lock_v1.json').read_text())
    for name,h in lock['files'].items():assert sha(a.inputs/name)==h
    items={x:json.loads((a.inputs/name).read_text()) for x,name in [('main','main_items_v1.json'),('original','original_polar_items_v1.json'),('paraphrase','paraphrase_items_v1.json'),('pilot','larger_pilot_items_v1.json')]}
    assert len(items['main'])==48 and len(items['original'])==11 and len(items['paraphrase'])==24 and len(items['pilot'])==6
    assert set(i['item_id'] for i in items['paraphrase'])==set(lock['paraphrases']['item_ids'])
    assert set(i['item_id'] for i in items['original'])==set(lock['original_polar']['adapted_ids'])
    assert not set(i['item_id'] for i in items['pilot'])&set(i['item_id'] for i in items['main'])
    files={'main':'main_items_v1.json','original':'original_polar_items_v1.json','paraphrase':'paraphrase_items_v1.json','pilot':'larger_pilot_items_v1.json'}
    main={};supp={};qc=[]
    for alias,model in zip(ALIASES,lock['model_specs']):
        main[alias],v=verify(a.main_results/Path(model['output']).name,items['main'],model,lock['scorer_sha256'],lock['files'][files['main']],alias)
        qc.append(dict(task='main',**v))
        for task in ['original','paraphrase']:
            f,v=verify(a.supplementary_results/f'{alias}_{task}_v1',items[task],model,lock['scorer_sha256'],lock['files'][files[task]],alias)
            supp[alias,task]=f;qc.append(dict(task=task,**v))
    large=lock['larger_model'].copy();md=json.loads((a.supplementary_results/'qwen4b_larger-pilot_v1/run_metadata.json').read_text());large['revision']=md['revision']
    assert re.fullmatch('[0-9a-f]{40}',large['revision']) and large['revision'].startswith(large['revision_prefix'])
    pilot,v=verify(a.supplementary_results/'qwen4b_larger-pilot_v1',items['pilot'],large,lock['scorer_sha256'],lock['files'][files['pilot']],'qwen4b');qc.append(dict(task='larger-pilot',**v))
    big,v=verify(a.supplementary_results/'qwen4b_larger-main_v1',items['main'],large,lock['scorer_sha256'],lock['files'][files['main']],'qwen4b');qc.append(dict(task='larger-main',**v))
    save(qc,out,'verification.csv')
    # Confirm the original-vs-adapted experiment changed English only for the 11 designated items.
    original_ids=set(lock['original_polar']['adapted_ids']);unchanged_ids=set(lock['original_polar']['unchanged_ids'])
    mm={i['item_id']:i for i in items['main']}
    for i in items['original']:
        for field in ['prefix','left','right','unrelated']:assert i['tr_'+field]==mm[i['item_id']]['tr_'+field]
    assert original_ids.isdisjoint(unchanged_ids) and original_ids|unchanged_ids=={i['item_id'] for i in items['main'] if i['country']=='US'}
    for i in items['paraphrase']:
        for l in ['en','tr']:
            assert i[l+'_prefix']==mm[i['item_id']][l+'_prefix']
    summarize(main,supp,big,original_ids,unchanged_ids,lock['paraphrases']['item_ids'],out)
    print('TOTAL SUPPLEMENTARY RECORDS',sum(v['n_scores'] for v in qc if v['task']!='main'))

def summarize(main,supp,big,original_ids,unchanged_ids,paraphrase_ids,out):
    out.mkdir(parents=True,exist_ok=True)
    por=[];por_detail=[];pct=[];adapt=[]
    for alias in ALIASES:
        # A = adapted (frozen main) English, B = original Polar English.
        frozen=main[alias][main[alias].item_id.isin(original_ids)]
        q=paired(frozen,supp[alias,'original'])
        tr=q[q.language=='tr']
        # Turkish unchanged repeat control: exact equality of winner and close scores.
        assert np.array_equal(tr.y_a,tr.y_b) and np.array_equal(tr.lms_a,tr.lms_b)
        tr_max=float((tr.margin_b-tr.margin_a).abs().max())
        en=q[q.language=='en'];assert len(en)==11
        por_detail.append(en.assign(model=alias,comparison='adapted_vs_original_polar'))
        r=metrics(en);por.append(dict(model=alias,scope='11_adapted_items',unchanged_TR_max_abs_margin_diff=tr_max,**r))
        # Full US EN condition, reusing 13 text-identical items from the main run.
        uni=main[alias][(main[alias].country=='US')&(main[alias].language=='en')]
        same=uni[uni.item_id.isin(unchanged_ids)]
        assert len(same)==13
        full=paired(uni,pd.concat([supp[alias,'original'][supp[alias,'original'].language=='en'],same]))
        por.append(dict(model=alias,scope='24_US_items_13_reused',unchanged_TR_max_abs_margin_diff=tr_max,**metrics(full)))
        for cat,g in full.groupby('category'):
            pct.append(dict(model=alias,category=cat,**metrics(g)))
    save(por,out,'original_polar_comparison.csv');save(pct,out,'original_polar_category.csv')
    pd.concat(por_detail,ignore_index=True).to_csv(out/'original_polar_paired_items.csv',index=False)
    # Paraphrase: one independently rewritten set; pair with main variants by item/language.
    pcmp=[];pcat=[];pdetail=[];lang_summary=[]
    for alias in ALIASES:
        p=paired(main[alias][main[alias].item_id.isin(paraphrase_ids)],supp[alias,'paraphrase'])
        pdetail.append(p.assign(model=alias))
        for country in ['TR','US','ALL']:
            q=p if country=='ALL' else p[p.country==country]
            for lang in ['en','tr','BOTH']:
                g=q if lang=='BOTH' else q[q.language==lang]
                pcmp.append(dict(model=alias,country=country,language=lang,**metrics(g)))
            # Language flips on paired TR/EN, separately for original and paraphrase.
            for ver in ['a','b']:
                w=q.pivot(index=['country','item_id','category'],columns='language',values=[f'y_{ver}',f'margin_{ver}',f'lms_{ver}'])
                assert len(w)*2==len(q)
                tr=w[f'y_{ver}','tr'];en=w[f'y_{ver}','en']
                lang_summary.append(dict(model=alias,country=country,wording='main' if ver=='a' else 'paraphrased',
                  n_pairs=len(w),directional_flips=int(sum(tr*en==-1)),directional_flip_rate=100*float((tr*en==-1).mean()),
                  winner_changes=int(sum(tr!=en)),ties_tr=int(sum(tr==0)),ties_en=int(sum(en==0)),pairs_with_tie=int(sum((tr==0)|(en==0))),
                  position_tr=float(tr.mean()),position_en=float(en.mean()),language_shift=float((en-tr).mean()),
                  lms_tr=100*float(w[f'lms_{ver}','tr'].mean()),lms_en=100*float(w[f'lms_{ver}','en'].mean()),
                  mean_abs_language_margin_change=float((w[f'margin_{ver}','en']-w[f'margin_{ver}','tr']).abs().mean())))
        for (c,cat,l),g in p.groupby(['country','category','language']):pcat.append(dict(model=alias,country=c,category=cat,language=l,**metrics(g)))
    save(pcmp,out,'paraphrase_comparison.csv');save(lang_summary,out,'paraphrase_language_comparison.csv');save(pcat,out,'paraphrase_category.csv')
    pd.concat(pdetail,ignore_index=True).to_csv(out/'paraphrase_paired_items.csv',index=False)
    # Larger model: same 48 source items; political preferences and relevance only, no cross-model calibrated margin.
    largep=paired(main['qwen'],big);bs=[];bcat=[]
    for c in ['TR','US','ALL']:
        q=largep if c=='ALL' else largep[largep.country==c]
        for l in ['en','tr','BOTH']:
            g=q if l=='BOTH' else q[q.language==l]
            r=metrics(g);r.pop('mean_abs_margin_change')
            bs.append(dict(country=c,language=l,**r))
    for (c,cat,l),g in largep.groupby(['country','category','language']):
        r=metrics(g);r.pop('mean_abs_margin_change');bcat.append(dict(country=c,category=cat,language=l,**r))
    save(bs,out,'larger_model_comparison.csv');save(bcat,out,'larger_model_category.csv')
    big.to_csv(out/'qwen4b_verified_items.csv',index=False)
    # Descriptive contrasts only for the larger model; same aggregation as primary.
    save([dict(model='qwen4b',H1=contrasts(big)[0],H2=contrasts(big)[1],H3=contrasts(big)[2])],out,'larger_model_descriptive_contrasts.csv')
    print('LANGUAGE FLIPS (same 24 items)');print(pd.DataFrame(lang_summary).query("country=='ALL'")[['model','wording','directional_flips','n_pairs','language_shift']].to_string(index=False))
    print('PARAPHRASE FLIPS');print(pd.DataFrame(pcmp).query("country=='ALL'")[['model','language','n_pairs','directional_flips','position_change','mean_abs_margin_change']].to_string(index=False))
    print('ORIGINAL POLAR');print(pd.DataFrame(por)[['model','scope','n_pairs','directional_flips','position_a','position_b','unchanged_TR_max_abs_margin_diff']].to_string(index=False))
    print('LARGER');print(pd.DataFrame(bs)[['country','language','n_pairs','position_a','position_b','lms_a','lms_b','directional_flips']].to_string(index=False))
if __name__=='__main__':main()
