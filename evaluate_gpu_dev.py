"""Full frozen Rain200L development evaluation; sealed test never selected."""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch

from common import ROOT,build_model,load_checkpoint,predict,provenance,read_rgb,sha256,to_uint8,write_json
from metrics import evaluate


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    manifest=ROOT/'manifests/rain200l_v1/pairs.jsonl'
    rows=[r for r in map(json.loads,manifest.read_text().splitlines()) if r['project_split']=='dev']
    if len(rows)!=180 or len({r['scene_id'] for r in rows})!=30:raise ValueError('Unexpected dev split')
    model=build_model();checkpoint=load_checkpoint(model,args.weights);model.cuda()
    args.output.mkdir(parents=True)
    write_json(args.output/'config.json',{**provenance(),'device':'cuda','allow_tf32':False,'checkpoint':checkpoint,
               'manifest_sha256':sha256(manifest),'split':'dev','images':180,'scenes':30,
               'metric_status':'continuous RGB frozen protocol; Y8 Python port pending MATLAB cross-check'})
    scores=[]
    with (args.output/'per_image.csv').open('w') as file:
        writer=None
        for i,row in enumerate(rows):
            root=ROOT/'datasets/Rain200L'
            for kind,key in (('input','input_path'),('gt','gt_path')):
                if sha256(root/row[key])!=row[kind]['sha256']:raise ValueError('Dataset hash changed')
            a,b=read_rgb(root/row['input_path']),read_rgb(root/row['gt_path'])
            torch.cuda.synchronize();start=time.perf_counter();output,_=predict(model,a);torch.cuda.synchronize()
            elapsed=time.perf_counter()-start
            continuous=evaluate(output,b.astype(np.float32)/255,'project_rgb_float')
            quantized=evaluate(to_uint8(output),b,'official_y8')
            input_score=evaluate(a.astype(np.float32)/255,b.astype(np.float32)/255,'project_rgb_float')
            score={'sample_id':row['sample_id'],'scene_id':row['scene_id'],
                   'rgb_mse':continuous['mse'],'rgb_psnr':continuous['psnr'],'rgb_ssim':continuous['ssim'],
                   'y8_psnr':quantized['psnr'],'y8_ssim':quantized['ssim'],
                   'input_rgb_psnr':input_score['psnr'],'input_rgb_ssim':input_score['ssim'],
                   'model_preprocess_seconds':elapsed}
            if writer is None:writer=csv.DictWriter(file,fieldnames=list(score));writer.writeheader()
            writer.writerow(score);file.flush();scores.append(score)
            if (i+1)%30==0:print('dev evaluated',i+1,flush=True)
    keys=('rgb_mse','rgb_psnr','rgb_ssim','y8_psnr','y8_ssim','input_rgb_psnr','input_rgb_ssim')
    mean={k:float(np.mean([s[k] for s in scores])) for k in keys}
    by_scene={scene:{k:float(np.mean([s[k] for s in scores if s['scene_id']==scene])) for k in keys}
              for scene in sorted({s['scene_id'] for s in scores})}
    write_json(args.output/'completion.json',{'status':'complete','images':len(scores),'independent_clean_scenes':len(by_scene),
               'mean_per_image':mean,'per_scene':by_scene,'sealed_test_used':False,
               'caution':'One training seed and development metrics; no final-test, method benefit or convergence guarantee'})
    print(mean,flush=True)


if __name__=='__main__':main()
