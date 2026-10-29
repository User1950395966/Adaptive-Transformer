"""Frozen-model verification on first two SPA test candidates; no model selection."""
import csv
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from common import ROOT, build_model, load_checkpoint, predict, provenance, read_rgb, sha256, to_uint8, write_json
from metrics import evaluate


def main():
    manifest=ROOT/'manifests/spad_upload_v1/pairs.jsonl'
    root=ROOT/'datasets/SPAD'
    output=ROOT/'runs/m3_spad_candidate_cpu_v1'
    if output.exists():
        raise FileExistsError('Fresh run directory required')
    rows=[r for r in map(json.loads,manifest.read_text().splitlines()) if r['original_split']=='test_1000_candidate']
    selected=sorted(rows,key=lambda r:int(r['sample_id'].rsplit('/',1)[1]))[:2]
    torch.set_num_threads(2)
    model=build_model()
    checkpoint=load_checkpoint(model,ROOT/'checkpoints/official/rainStreak_ASTv2_user.pth')
    output.mkdir(parents=True)
    write_json(output/'config.json',{**provenance(),'checkpoint':checkpoint,'manifest_sha256':sha256(manifest),
                'samples':[r['sample_id'] for r in selected],'selection':'first two numeric IDs fixed before reading model output',
                'purpose':'frozen original model inference/metric verification; no diagnostics or hyperparameter selection',
                'protocol_limit':'SPA public test candidate; equality to AST-v2 real_test_1000.txt not established',
                'metric_limit':'Y8 Python port; MATLAB cross-check pending','planned_forwards':2,'threads':2})
    scores=[]
    for row in selected:
        for kind,pathkey in (('input','input_path'),('gt','gt_path')):
            if sha256(root/row[pathkey])!=row[kind]['sha256']:
                raise ValueError('Dataset changed after audit')
        a,b=read_rgb(root/row['input_path']),read_rgb(root/row['gt_path'])
        start=time.perf_counter();pred,padding=predict(model,a);seconds=time.perf_counter()-start
        quantized=to_uint8(pred)
        target=output/(row['sample_id'].replace('/','_')+'.png');Image.fromarray(quantized).save(target)
        inp=evaluate(a,b,'official_y8');out=evaluate(quantized,b,'official_y8')
        float_scores=evaluate(pred,b.astype(np.float32)/255,'project_rgb_float')
        score={'sample_id':row['sample_id'],'scene_id':row['scene_id'],'input_y8_psnr':inp['psnr'],
               'input_y8_ssim':inp['ssim'],'output_y8_psnr':out['psnr'],'output_y8_ssim':out['ssim'],
               'output_rgb_float_psnr':float_scores['psnr'],'output_rgb_float_mse':float_scores['mse'],
               'cpu_seconds':seconds,'output_sha256':sha256(target),**padding}
        scores.append(score);print(score,flush=True)
        with (output/'per_image.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(score));writer.writeheader();writer.writerows(scores)
    write_json(output/'completion.json',{'status':'passed','images':len(scores),'mean_output_y8_psnr':float(np.mean([s['output_y8_psnr'] for s in scores])),
                'mean_output_y8_ssim':float(np.mean([s['output_y8_ssim'] for s in scores])),
                'official_result_reproduction_complete':False,'model_or_budget_selected_from_test':False})


if __name__=='__main__':
    main()
