"""Compare the shipped AIGC policy with task-scoped, corroborated fusion.
Runs native detectors on a deterministic balanced test slice; never fits thresholds.
Usage: python scripts/eval_generation_guard.py --per-class 20
"""
from pathlib import Path
import argparse, gc, json, subprocess, sys, types
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from PIL import Image
from services.core.config import get_settings
from services.orchestrator.evidence_fusion import fuse

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--per-class',type=int,default=20);parser.add_argument('--split',choices=['dev','test'],default='test');args=parser.parse_args()
    out=ROOT/('.cache/generation-guard' if args.split=='test' else '.cache/generation-dev');out.mkdir(parents=True,exist_ok=True)
    legacy=types.ModuleType('legacy_fusion')
    source=subprocess.check_output(['git','show','HEAD:services/orchestrator/evidence_fusion.py'],cwd=ROOT,text=True,encoding='utf-8')
    exec(compile(source,'legacy_fusion.py','exec'),legacy.__dict__)
    rows=[]
    for label,folder in [(0,'real'),(1,'fake')]:
        paths=sorted((ROOT/f'eval/data/genimage_subset/{args.split}'/folder).glob('*'))
        for path in paths[:args.per_class]:rows.append({'path':str(path.relative_to(ROOT)),'label':label,'results':[]})
    from services.image_forensics.effort_adapter import EffortAdapter
    from services.image_forensics.npr_adapter import NPRAdapter
    from services.image_forensics.univfd_adapter import UnivFDAdapter
    import torch
    torch.set_num_threads(4)
    for name,cls in [('effort',EffortAdapter),('npr',NPRAdapter),('univfd',UnivFDAdapter)]:
        print('loading',name,flush=True)
        adapter=cls(get_settings().model(name));adapter.load_model()
        if adapter.backend!='native':raise RuntimeError(f'{name} unavailable: cannot claim native benchmark')
        for i,row in enumerate(rows):
            image=np.array(Image.open(ROOT/row['path']).convert('RGB'))
            result=adapter.run({'image':image,'source_path':str(ROOT/row['path'])})
            if result.backend!='native' or result.status!='ok':raise RuntimeError(f'{name} failed at {i}')
            row['results'].append(result)
            if (i+1)%10==0:print(name,i+1,'/',len(rows),flush=True)
        del adapter;gc.collect();torch.cuda.empty_cache()
    # Disable only the newly introduced consensus switch for the baseline;
    # legacy source otherwise uses exactly the same fixed calibration files.
    summary={}
    for title,fn in [('before',lambda rs:legacy.fuse(rs,planned=['effort','npr','univfd'])),('after',lambda rs:fuse(rs,planned=['effort','npr','univfd'],analysis_mode='aigc'))]:
        counts={'real':0,'fake':0,'false_positive':0,'detected_fake':0,'missed_fake':0,'review_real':0,'review_fake':0}
        for row in rows:
            result=fn(row['results']);row[title]=result.model_dump(mode='json');positive=row['label']==1
            counts['fake' if positive else 'real']+=1
            if result.verdict=='manipulated':counts['detected_fake' if positive else 'false_positive']+=1
            elif result.verdict=='inconclusive':counts['review_fake' if positive else 'review_real']+=1
            elif positive:counts['missed_fake']+=1
        summary[title]=counts
    for row in rows:row['results']=[r.model_dump(mode='json') for r in row['results']]
    (out/'runs.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
