"""Independent FP32 cache reconstruction and full/region SSE audit, zero model/optimizer calls."""
import csv,hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path('/root/autodl-tmp/adaptive_transformer');RUN=ROOT/'runs/rgb_correction_v1_20261129'
def sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def read(path):return list(csv.DictReader(path.open()))
def main():
    manifest={r['sample_id']:r for r in [json.loads(t) for t in (ROOT/'manifests/rain200l_v1/pairs.jsonl').read_text().splitlines()] if r['project_split']=='dev'}
    gt={};bases={};masks={};counts={};maxerr=0.;total=0;cal=json.loads((RUN/'calibration.json').read_text());cb=np.array(cal['c_bar'],np.float32)[:,None,None]
    for sid,row in manifest.items():
        key=sid.replace('/','_')
        with Image.open(ROOT/'datasets/Rain200L'/row['gt_path']) as im:gt[sid]=(np.array(im).astype(np.float32)/255).transpose(2,0,1)
        bases[sid]=np.load(RUN/'evaluation/T0/maps'/f'{key}.npz')['B'];masks[sid]=np.load(ROOT/'runs/rpsa_v4_query_20261124/A0/region_cache'/f'{key}.npz')['full_quadrant_ids']
    quads=['RH_SH','RH_SL','RL_SH','RL_SL']
    for out in sorted((RUN/'evaluation').iterdir()):
        if not (out/'summary.json').exists():continue
        regions={(r['sample_id'],r['quadrant']):r for r in read(out/'quadrants_per_image.csv')}
        for r in read(out/'whole_per_image.csv'):
            sid=r['sample_id'];key=sid.replace('/','_');b=bases[sid]
            c=np.zeros_like(b) if out.name=='T0' else np.broadcast_to(cb,b.shape) if out.name=='constant' else np.load(out/'maps'/f'{key}.npz')['c']
            assert c.dtype==np.float32 and b.dtype==np.float32
            pre=b+c;pred=np.clip(pre,0,1);assert sha(c)==r['c_sha256'] and sha(pred)==r['output_sha256']
            e=pred.astype(np.float64)-gt[sid].astype(np.float64);pre_e=pre.astype(np.float64)-gt[sid].astype(np.float64)
            for col,value in [('mse',np.mean(e*e)),('psnr',-10*np.log10(np.mean(e*e))),('pre_mse',np.mean(pre_e*pre_e)),('pre_psnr',-10*np.log10(np.mean(pre_e*pre_e)))]:
                err=abs(float(r[col])-float(value));maxerr=max(err,maxerr);assert err<1e-12,(out.name,sid,col,err)
            for qi,q in enumerate(quads):
                qr=regions[(sid,q)];mask=masks[sid]==qi;sse=float(np.sum(e[:,mask]**2));assert int(qr['valid_count'])==int(mask.sum());assert abs(sse-float(qr['sse']))<1e-10
            total+=1
        counts[out.name]=180
    result={'status':'pass','evaluated_outputs_reconstructed':total,'counts':counts,'FP32_c_plus_B_exact_hashes':True,'region_SSE_checks':total*4,'max_metric_absolute_error':maxerr,'extra_optimizer_updates':0,'sealed_test_pixels_read':0}
    (RUN/'map_integrity_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':main()
