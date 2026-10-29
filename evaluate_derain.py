"""Score explicit-ID predictions against an audited manifest."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from common import read_rgb, sha256, write_json
from metrics import evaluate


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--predictions',type=Path,required=True)
    p.add_argument('--split',choices=('engineering_fixture','dev','sealed_test'),required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    rows=[json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    rows=[r for r in rows if r['project_split']==args.split]
    if not rows:
        raise ValueError('Selected split empty')
    ids=[Path(r['input_path']).stem for r in rows]
    if len(set(ids))!=len(ids):
        raise ValueError('Prediction filename collision')
    scores=[]
    for row,sample in zip(rows,ids):
        gt_path=args.root/row['gt_path']
        if sha256(gt_path)!=row['gt']['sha256']:
            raise ValueError(f'GT changed since audit: {gt_path}')
        pred=read_rgb(args.predictions/(sample+'.png'))
        gt=read_rgb(gt_path)
        metrics=evaluate(pred,gt,'official_y8')
        scores.append({'sample_id':row['sample_id'],'scene_id':row['scene_id'],**metrics})
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'per_image.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(scores[0]));writer.writeheader();writer.writerows(scores)
    average={key:float(np.mean([r[key] for r in scores])) for key in ('mse','psnr','ssim')}
    # JSON Infinity is invalid; preserve its meaning explicitly.
    average={k:v if np.isfinite(v) else str(v) for k,v in average.items()}
    write_json(args.output/'summary.json',{'protocol':'official_y8','metric_status':'Python port; MATLAB cross-check pending',
                'split':args.split,'images':len(scores),'manifest_sha256':sha256(args.manifest),'mean_per_image':average})
    print(average)


if __name__=='__main__':
    main()
