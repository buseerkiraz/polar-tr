"""Reproduce reported statistical tables from text-free, verified item diagnostics."""
from pathlib import Path
import argparse
import json
import pandas as pd
from analyze_main import summarize as primary_summary
from analyze_supplementary import summarize as supplementary_summary

ROOT = Path(__file__).resolve().parents[2]
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'build/replay')
    args = parser.parse_args()
    release = ROOT/'results/replay'
    provenance = pd.read_csv(ROOT/'data/metadata/final_item_provenance.csv', keep_default_na=False, dtype=str)
    config = json.loads((ROOT/'configs/experiment_manifest.json').read_text())
    main_scores = pd.read_csv(release/'main_item_scores.csv', keep_default_na=False)
    extra = pd.read_csv(release/'supplementary_item_scores.csv', keep_default_na=False)
    assert len(provenance)==48 and provenance.item_id.is_unique
    assert len(main_scores)==288 and not main_scores.duplicated(['model','item_id','language']).any()
    assert len(extra)==306 and not extra.duplicated(['model','task','item_id','language']).any()
    assert set(main_scores.y).issubset({-1,0,1}) and set(extra.y).issubset({-1,0,1})
    m=main_scores.merge(provenance,on=['country','item_id','category'],validate='many_to_one')
    primary_summary(m,args.output/'primary')
    models=('qwen','eurollm','mecellem')
    frames={a:main_scores[main_scores.model==a].copy() for a in models}
    supp={(a,t):extra[(extra.model==a)&(extra.task==t)].drop(columns='task') for a in models for t in ['original','paraphrase']}
    big=extra[extra.task=='larger-main'].drop(columns='task')
    supplementary_summary(frames,supp,big,set(config['original_polar']['adapted_ids']),
                          set(config['original_polar']['unchanged_ids']),
                          config['paraphrases']['item_ids'],args.output/'supplementary')
    # These verification summaries describe checks performed in the full runs;
    # public replay does not repeat token-level verification.
    print('Recomputed primary and supplementary statistical tables:',args.output)
if __name__=='__main__':main()
