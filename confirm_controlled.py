"""Second-head and second-rain M4 confirmation with unchanged proxy."""
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.stats import spearmanr
import torch
import torch.nn.functional as F

from capture_attention import capture_attention
from common import ROOT, build_model, load_checkpoint, pad_input, predict, provenance, sha256, write_json
from diagnose_controlled import add_effect, append_state, error_metrics, local_residual, read_pair
from intervene_channels import deletion_masks

OUT=ROOT/'runs/m4_confirmation_v2'
CONFIG=ROOT/'project/configs/diagnostic_confirmation_v1.json'


def main():
    assert not OUT.exists(), 'Never overwrite old experiments'
    first=ROOT/'runs/m4_controlled_v1'
    assert json.loads((first/'completion.json').read_text())['status']=='complete'
    settings=json.loads(CONFIG.read_text())
    parent=json.loads((first/'config.json').read_text())
    frozen=json.loads((first/'training_proxy_normalization.json').read_text())
    manifest=ROOT/'manifests/rain200l_v1/pairs.jsonl'
    assert sha256(manifest)==parent['manifest_sha256']
    rows=list(map(json.loads,manifest.read_text().splitlines()))
    scenes={}
    for row in sorted(rows,key=lambda r:int(r['sample_id'].split('/')[-1])):
        if row['project_split']=='dev':scenes.setdefault(row['scene_id'],[]).append(row)
    assert len(scenes)==30 and all(len(v)==6 for v in scenes.values())
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    model=build_model(); checkpoint=load_checkpoint(model,Path(parent['checkpoint']['path']));model.cuda()
    assert checkpoint['sha256']==parent['checkpoint']['sha256']
    OUT.mkdir()
    write_json(OUT/'config.json',{**provenance(),'device':'cuda','tf32':False,'settings':settings,
               'settings_sha256':sha256(CONFIG),'checkpoint':checkpoint,'manifest_sha256':sha256(manifest),
               'normalization_sha256':sha256(first/'training_proxy_normalization.json'),
               'parent_execution_sha256':parent['execution_sha256'],
               'scene_samples':[[r['sample_id'] for r in v[:2]] for v in scenes.values()]})
    start=time.perf_counter();forwards=0
    def forward(image,layer=None,records=None,mask=None,reliability=None):
        nonlocal forwards
        if layer is None:out,padding=predict(model,image)
        else:
            with capture_attention(model,[layer],records,masks=None if mask is None else {layer:mask},
                                   reliability=None if reliability is None else {layer:reliability}):
                out,padding=predict(model,image)
        forwards+=1
        return out,padding
    for scene_index,(scene_id,versions) in enumerate(scenes.items()):
        # PNG encoding bytes can differ for identical clean pixels. Scene identity
        # was established on decoded pixels; verify that identity directly.
        _,clean0=read_pair(versions[0]);_,clean1=read_pair(versions[1])
        assert np.array_equal(clean0,clean1), 'Paired rain versions have different clean pixels'
        del clean0,clean1
        result={'scene_id':scene_id,'group':[],'single':[],'reliability':[],'scores':[],'baselines':[]}
        for version,row in enumerate(versions[:2]):
            image,clean=read_pair(row);gt=clean.astype(np.float32)/255
            residual=local_residual(image,clean);rain=residual>=frozen['p75']
            dy,dx=np.gradient(gt.mean(-1));gradient=np.hypot(dx,dy)
            regions={'rain_proxy':rain,'structure_proxy':(gradient>=np.quantile(gradient,.75)) & ~rain,'low_rain_proxy':~rain}
            baseline,padding=forward(image);base=error_metrics(baseline,gt,regions)
            result['baselines'].append({'version':version,'sample_id':row['sample_id'],**base})
            reliability,_=pad_input(torch.from_numpy(1-np.clip(residual/frozen['p95'],0,1))[None,None])
            for layer_index,layer in enumerate(parent['execution']['layers'] if version else [settings['selection_layer']]):
                records={};observed,_=forward(image,layer,records)
                assert np.array_equal(observed,baseline)
                record=records[layer]
                if layer==settings['selection_layer']:
                    channels=record['h'].shape[-1];assert channels==24
                    for head in ([1] if version==0 else [0,1]):
                        cell=f'v{version}_h{head}'
                        stats={'cell':cell,'layer':layer,'head':head,'sample_id':row['sample_id'],
                               **{k:record[k][0,head].tolist() for k in ('h','u','a')}}
                        result['scores'].append(stats)
                        masks=deletion_masks(record,head,6,settings['seed']+scene_index*100+version*10+head)
                        for name,mask,indices in masks:
                            modified,_=forward(image,layer,mask=mask)
                            result['group'].append({'cell':cell,'strategy':name,'deleted_indices':indices,
                                                    **add_effect(error_metrics(modified,gt,regions),base)})
                        if version==0:
                            effects=[]
                            for channel in range(channels):
                                mask=torch.ones_like(record['h'],dtype=torch.bool);mask[:,head,channel]=False
                                modified,_=forward(image,layer,mask=mask)
                                effect=add_effect(error_metrics(modified,gt,regions),base);effects.append(effect['delta_mse'])
                                result['single'].append({'cell':cell,'channel':channel,**effect})
                            stats['single_spearman']={k:float(spearmanr(stats[k],effects).statistic) for k in ('h','u','a')}
                if version==1:
                    h,w=reliability.shape[-2:];scale=(4,2,1)[layer_index]
                    oracle=F.interpolate(reliability,size=(h//scale,w//scale),mode='area')
                    assert oracle.numel()==record['V'].shape[-1]
                    maps=[('ones',torch.ones_like(oracle)),('constant',torch.full_like(oracle,float(oracle.mean()))),('oracle',oracle)]
                    gen=torch.Generator().manual_seed(settings['seed']+10000+scene_index*10+layer_index)
                    for repeat in range(5):maps.append((f'shuffle_{repeat}',oracle.flatten()[torch.randperm(oracle.numel(),generator=gen)].reshape_as(oracle)))
                    del record,records
                    for name,r in maps:
                        modified,_=forward(image,layer,reliability=r)
                        if name in ('ones','constant'):assert np.allclose(modified,baseline,atol=2e-6,rtol=1e-5)
                        result['reliability'].append({'layer':layer,'strategy':name,'maxabs':float(np.abs(modified-baseline).max()),
                                                      **add_effect(error_metrics(modified,gt,regions),base)})
                else:del record,records
        write_json(OUT/f'scene_{scene_index:02d}.json',result)
        progress={'status':'running','scenes':scene_index+1,'planned_scenes':30,'forwards':forwards,
                  'wall_seconds':time.perf_counter()-start,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
                  'peak_reserved_bytes':torch.cuda.max_memory_reserved()}
        write_json(OUT/'progress.json',progress);print('SCENE',scene_index+1,json.dumps(progress),flush=True)
        if scene_index==7:append_state('M4第二head与第二雨版本复核首8场景完成',f'- 采用冻结配置diagnostic_confirmation_v1，完成8/30场景、{forwards}次前向，全1/常数/抓取检查通过；代理与归一化未改，继续全部30。证据{OUT}。')
    assert forwards==3060
    complete={**progress,'status':'complete','sealed_test_used':False,'training_started':False}
    write_json(OUT/'completion.json',complete);write_json(OUT/'progress.json',complete)
    append_state('M4第二head与第二雨版本原始复核完成',f'- 全30场景完成3060次前向，最早层第二head/另一雨版本组删除与第二head单通道、三层另一雨版本可靠性/打乱控制均保存于{OUT}。同clean的head/雨版本不增加独立n；待配对汇总判断，不启动M5/M6。')


if __name__=='__main__':
    try:main()
    except BaseException as exc:
        if OUT.exists():write_json(OUT/'failure.json',{'type':type(exc).__name__,'message':str(exc)})
        raise
