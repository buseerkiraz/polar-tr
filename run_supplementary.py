"""Run supplementary experiments separately from the frozen primary experiment."""
import argparse, hashlib, json, subprocess, sys, re
from pathlib import Path
ROOT=Path(__file__).resolve().parent
D=ROOT/'private/supplementary'
SCORER=ROOT/'scripts/evaluation/score_continuations.py'
LOCK=json.loads((D/'supplementary_lock_v1.json').read_text())
ALIASES=('qwen','eurollm','mecellem')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def larger_revision():
    from huggingface_hub.constants import HF_HUB_CACHE
    cache=Path(HF_HUB_CACHE)/'models--Qwen--Qwen3-4B-Base'/'snapshots'
    prefix=LOCK['larger_model']['revision_prefix']
    matches=[x.name for x in cache.glob(prefix+'*') if x.is_dir() and re.fullmatch('[0-9a-f]{40}',x.name)]
    if len(matches)!=1:raise SystemExit('Download the specified Qwen3-4B-Base revision first; exactly one full cached commit matching '+prefix+' is required.')
    return matches[0]
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--task',required=True,choices=['original','paraphrase','larger-pilot','larger-main'])
    ap.add_argument('--model',choices=(*ALIASES,'all'),default='all')
    ap.add_argument('--device',choices=['mps','cpu','auto'],default='mps')
    ap.add_argument('--approve-paraphrases',action='store_true',help='Use only after reviewing and approving every proposed paraphrase.')
    args=ap.parse_args()
    for name,h in LOCK['files'].items():
        if sha(D/name)!=h:raise SystemExit('Input hash mismatch: '+name)
    if sha(SCORER)!=LOCK['scorer_sha256']:raise SystemExit('Scorer hash mismatch')
    if args.task=='paraphrase' and not args.approve_paraphrases:raise SystemExit('Review and approve all paraphrases before adding --approve-paraphrases.')
    taskfile={'original':'original_polar_items_v1.json','paraphrase':'paraphrase_items_v1.json','larger-pilot':'larger_pilot_items_v1.json','larger-main':'main_items_v1.json'}[args.task]
    if args.task.startswith('larger'):
        if args.model not in ('all','qwen'):raise SystemExit('Larger tasks are only Qwen3-4B-Base.')
        rev=larger_revision()
        chosen=[('qwen4b',{'model':LOCK['larger_model']['model'],'revision':rev})]
        if args.task=='larger-main':
            pilot=ROOT/'results_supplementary/qwen4b_larger-pilot_v1/run_metadata.json'
            if not pilot.is_file():raise SystemExit('Run larger-pilot first.')
            j=json.loads(pilot.read_text())
            if not(j.get('status')=='passed' and j.get('revision')==rev and j.get('model')==chosen[0][1]['model'] and j.get('input_sha256')==sha(D/'larger_pilot_items_v1.json') and j.get('script_sha256')==sha(SCORER)):raise SystemExit('Larger pilot not verified: stop.')
    else:
        chosen=[(a,m) for a,m in zip(ALIASES,LOCK['model_specs']) if args.model in ('all',a)]
    for a,m in chosen:
        dest=ROOT/'results_supplementary'/f'{a}_{args.task}_v1'
        if dest.exists():raise SystemExit(f'Existing output folder: {dest}. Preserve prior runs; select an unrun model or rename failed output before retry.')
        cmd=[sys.executable,str(SCORER),'--input',str(D/taskfile),'--output',str(dest),'--model',m['model'],'--revision',m['revision'],'--device',args.device,'--repeats','2']
        subprocess.run(cmd,check=True)
    print('Selected supplementary runs passed. Keep output private.')
if __name__=='__main__':main()
