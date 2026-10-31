"""Frozen M4 interventions on controlled dev scenes; never opens sealed test."""
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.stats import spearmanr
import torch
import torch.nn.functional as F

from capture_attention import aggregate, capture_attention
from common import ROOT, build_model, load_checkpoint, pad_input, predict, provenance, read_rgb, sha256, write_json
from intervene_channels import concentration, deletion_masks

OUT = ROOT/'runs/m4_controlled_v1'
STATE = Path('/root/autodl-fs/adaptive_transformer/Project_State.md')
CONFIG = ROOT/'project/configs/diagnostic_execution_v1.json'


def append_state(title, body):
    with STATE.open('a') as f:
        f.write(f'\n## {title}｜{datetime.now(timezone.utc).isoformat()}\n\n{body}\n')


def local_residual(image, gt):
    return uniform_filter(np.abs(image.astype(np.float32)/255-gt.astype(np.float32)/255).mean(-1), size=7, mode='reflect')


def normalize_training(rows):
    histogram = np.zeros(4096, dtype=np.int64)
    count = 0
    for row in rows:
        if row['project_split'] != 'train': continue
        image, gt = read_pair(row)
        sample = local_residual(image, gt)[::8, ::8]
        histogram += np.histogram(sample, bins=4096, range=(0, 1))[0]
        count += 1
    assert count == 1620
    percentile = lambda q: (int(np.searchsorted(histogram.cumsum(), q*histogram.sum()))+1)/4096
    result = {'images': count, 'split': 'train', 'p75': percentile(.75), 'p95': percentile(.95),
              'sampled_pixels': int(histogram.sum()), 'histogram': histogram.tolist(),
              'config_sha256': sha256(CONFIG), 'test_used': False}
    assert result['p95'] > result['p75'] > 0
    write_json(OUT/'training_proxy_normalization.json', result)
    return result


def read_pair(row):
    root = ROOT/'datasets/Rain200L'
    for kind, key in (('input', 'input_path'), ('gt', 'gt_path')):
        if sha256(root/row[key]) != row[kind]['sha256']: raise ValueError('Dataset hash changed')
    return read_rgb(root/row['input_path']), read_rgb(root/row['gt_path'])


def error_metrics(prediction, gt, regions):
    error = np.square(prediction.astype(np.float64)-gt.astype(np.float64)).mean(-1)
    mse = float(error.mean())
    result = {'mse': mse, 'psnr': float(-10*np.log10(mse))}
    for name, mask in regions.items():
        result[name+'_mse'] = float(error[mask].mean()) if mask.any() else None
    return result


def add_effect(score, baseline):
    return {**score, **{'delta_'+key: value-baseline[key] if value is not None else None
                       for key, value in score.items()}}


def write_csv(path, rows):
    with path.open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def main():
    if OUT.exists(): raise FileExistsError('Use a fresh run id; never overwrite diagnostic evidence')
    config = json.loads(CONFIG.read_text())
    manifest = ROOT/'manifests/rain200l_v1/pairs.jsonl'
    assert sha256(manifest) == 'c966ffbbc273e23253527268c67d85115bedd2f03423935a64131ea60fa51214'
    rows = list(map(json.loads, manifest.read_text().splitlines()))
    representatives = {}
    for row in sorted(rows, key=lambda r:int(r['sample_id'].split('/')[-1])):
        if row['project_split']=='dev': representatives.setdefault(row['scene_id'], row)
    dev = list(representatives.values()); assert len(dev)==30
    assert json.loads((ROOT/'runs/m3_baseline_review_2026-10-31/review.json').read_text())['status']=='review_passed_for_frozen_diagnostics'
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    model = build_model(); checkpoint = load_checkpoint(model, ROOT/'runs/m3_baseline_rain200l_v2_seed100/best.pth'); model.cuda()
    assert checkpoint['sha256']=='46b4ef422a2729af2ecb53fc8770afceff6894702fd457a894562712b7c5e72a'
    OUT.mkdir()
    write_json(OUT/'config.json', {**provenance(), 'device':'cuda', 'tf32':False, 'execution':config,
               'execution_sha256':sha256(CONFIG), 'parent_sha256':sha256(CONFIG.with_name('diagnostic_followup_v1.json')),
               'checkpoint':checkpoint, 'manifest_sha256':sha256(manifest), 'rows':dev})
    start = time.perf_counter(); timings = []; forwards = 0
    def forward(image, layer=None, records=None, mask=None, reliability=None, gather=False):
        nonlocal forwards
        torch.cuda.synchronize(); tick=time.perf_counter()
        if layer is None: output, padding = predict(model, image)
        else:
            with capture_attention(model, [layer], records,
                                   masks=None if mask is None else {layer:mask},
                                   reliability=None if reliability is None else {layer:reliability}, gather=gather):
                output, padding = predict(model, image)
        torch.cuda.synchronize(); timings.append(time.perf_counter()-tick); forwards+=1
        return output, padding

    normalization = normalize_training(rows)
    print('TRAIN_PROXY', normalization['p75'], normalization['p95'], flush=True)
    references = {r['sample_id']:float(r['rgb_mse']) for r in csv.DictReader((ROOT/'runs/m3_baseline_rain200l_v2_seed100/best_dev_metrics/per_image.csv').open())}
    for scene_index, row in enumerate(dev):
        image, clean = read_pair(row); gt=clean.astype(np.float32)/255
        residual = local_residual(image, clean)
        gray = gt.mean(-1); dy, dx = np.gradient(gray); gradient = np.hypot(dx,dy)
        rain = residual >= normalization['p75']
        regions = {'rain_proxy':rain, 'structure_proxy':(gradient>=np.quantile(gradient,.75)) & ~rain, 'low_rain_proxy':~rain}
        baseline, padding = forward(image)
        baseline_score = error_metrics(baseline, gt, regions)
        assert abs(baseline_score['mse']-references[row['sample_id']])<1e-9
        reliability = torch.from_numpy(1-np.clip(residual/normalization['p95'],0,1))[None,None]
        reliability, _ = pad_input(reliability)
        padded_h, padded_w = reliability.shape[-2:]
        residual_padded, _ = pad_input(torch.from_numpy(residual)[None,None])
        scene = {'sample_id':row['sample_id'], 'scene_id':row['scene_id'], 'baseline':baseline_score,
                 'padding':padding, 'region_pixels':{k:int(v.sum()) for k,v in regions.items()},
                 'group':[], 'reliability':[], 'single_channel':[], 'attention':[], 'identity':[]}
        for layer_index, layer in enumerate(config['layers']):
            records={}; observed,_=forward(image,layer,records)
            if not np.array_equal(observed, baseline): raise AssertionError('Capture changes baseline')
            record=records[layer]; channels=record['h'].shape[-1]; heads=record['h'].shape[1]
            spatial=(padded_h//(4,2,1)[layer_index], padded_w//(4,2,1)[layer_index])
            assert spatial[0]*spatial[1]==record['V'].shape[-1]
            oracle=F.interpolate(reliability, size=spatial, mode='area')
            residual_small=F.interpolate(residual_padded,size=spatial,mode='area').flatten().numpy()
            v_energy=record['V'][0,0].square().numpy()
            rainy_small=residual_small>=normalization['p75']
            channel_rain_ratio=(v_energy[:,rainy_small].mean(-1)/(v_energy.mean(-1)+1e-12)).tolist() if rainy_small.any() else None
            deleted=math.ceil(channels*.25)
            stats={'layer':layer,'head':0,'heads_total':heads,'channels':channels,'deleted':deleted,
                   **{key:record[key][0,0].tolist() for key in ('h','u','a')},
                   'A0_top25_mass':concentration(record['h'][0,0],deleted),
                   'u_top25_mass':concentration(record['u'][0,0],deleted),
                   'B_negative_fraction':float((record['B'][0,0]<0).float().mean()),
                   'L_range':[float(record['L'].min()),float(record['L'].max())],
                   'scale_range':[float(record['scale'].min()),float(record['scale'].max())],
                   'shift_range':[float(record['shift'].min()),float(record['shift'].max())],
                   'V_rain_proxy_energy_ratio':channel_rain_ratio,
                   'score_vs_rain_proxy_energy_spearman':{key:float(spearmanr(record[key][0,0],channel_rain_ratio).statistic) for key in ('h','u','a')} if channel_rain_ratio else None}
            scene['attention'].append(stats)
            if scene_index==0:
                # Test both mask/gather and B-column/V-row equivalence, with a common k in every head.
                identity_mask=torch.ones_like(record['h'],dtype=torch.bool)
                rho1,_=forward(image,layer,mask=identity_mask,gather=True)
                assert np.allclose(rho1,baseline,atol=2e-6,rtol=1e-5)
                identity_mask[...,:deleted]=False
                masked,_=forward(image,layer,mask=identity_mask)
                gathered,_=forward(image,layer,mask=identity_mask,gather=True)
                assert np.allclose(masked,gathered,atol=2e-6,rtol=1e-5)
                b,v=record['B'],record['V']
                bmasked=aggregate(b,v,identity_mask)
                vmasked=b @ (v*identity_mask.unsqueeze(-1))
                assert torch.allclose(bmasked,vmasked,atol=2e-6,rtol=1e-5)
                scene['identity'].append({'layer':layer,'capture_exact':True,'rho1_maxabs':float(np.abs(rho1-baseline).max()),
                                          'mask_gather_maxabs':float(np.abs(masked-gathered).max()),
                                          'B_column_V_row_maxabs':float((bmasked-vmasked).abs().max())})
                del b,v,bmasked,vmasked
            masks=deletion_masks(record,0,deleted,config['seed']+scene_index*10+layer_index)
            for name,mask,indices in masks:
                modified,_=forward(image,layer,mask=mask)
                scene['group'].append({'layer':layer,'head':0,'strategy':name,'deleted_indices':indices,
                                       **add_effect(error_metrics(modified,gt,regions),baseline_score)})
            if layer==config['single_channel_layer']:
                single_effect=[]
                for channel in range(channels):
                    mask=torch.ones_like(record['h'],dtype=torch.bool); mask[:,0,channel]=False
                    modified,_=forward(image,layer,mask=mask)
                    effect=add_effect(error_metrics(modified,gt,regions),baseline_score)
                    single_effect.append(effect['delta_mse'])
                    scene['single_channel'].append({'layer':layer,'head':0,'channel':channel,**effect})
                stats['single_channel_spearman']={key:float(spearmanr(stats[key],single_effect).statistic) for key in ('h','u','a')}
            # Raw tensors are released per layer. Only summaries/masks survive.
            del record, records, v_energy
            gen=torch.Generator().manual_seed(config['seed']+10000+scene_index*10+layer_index)
            control_maps=[('ones',torch.ones_like(oracle)),('constant',torch.full_like(oracle,float(oracle.mean()))),('oracle',oracle)]
            for repeat in range(5):
                control_maps.append((f'shuffle_{repeat}',oracle.flatten()[torch.randperm(oracle.numel(),generator=gen)].reshape_as(oracle)))
            for repeat in range(5): control_maps.append((f'random_{repeat}',torch.rand(oracle.shape,generator=gen)))
            for name,r in control_maps:
                modified,_=forward(image,layer,reliability=r)
                if name in ('ones','constant') and not np.allclose(modified,baseline,atol=2e-6,rtol=1e-5):
                    raise AssertionError(f'Reliability identity failed {layer} {name}')
                scene['reliability'].append({'layer':layer,'strategy':name,'r_mean':float(r.mean()),
                    'r_std':float(r.std()),'maxabs_from_baseline':float(np.abs(modified-baseline).max()),
                    **add_effect(error_metrics(modified,gt,regions),baseline_score)})
        scene['cumulative_forwards']=forwards
        write_json(OUT/f'scene_{scene_index:02d}.json',scene)
        progress={'status':'running','completed_scenes':scene_index+1,'total_scenes':30,'forwards':forwards,
                  'wall_seconds':time.perf_counter()-start,'median_model_preprocess_seconds':float(np.median(timings)),
                  'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved()}
        write_json(OUT/'progress.json',progress)
        print('SCENE',scene_index+1,row['sample_id'],json.dumps(progress),flush=True)
        if scene_index==7:
            write_json(OUT/'first8_instrumentation_cost.json',progress)
            append_state('M4受控诊断首8场景工程与成本阶段完成',
                f"- 3层head0预声明实验已完成8独立场景，所有capture/全1/空间常数身份及首图mask-gather/B列-V行等价性通过；{forwards}次前向，累计{progress['wall_seconds']:.1f}秒，峰值allocated {progress['peak_allocated_bytes']/2**30:.3f} GiB。\n- 归一化只读取1620对train；中间证据{OUT}。未根据结果挑层/比例，按既定规则继续全部30场景；不把首8结果当机制结论。")
    group=[]; reliability_rows=[]; single=[]
    for path in sorted(OUT.glob('scene_*.json')):
        scene=json.loads(path.read_text())
        for key,target in (('group',group),('reliability',reliability_rows),('single_channel',single)):
            for effect in scene[key]: target.append({'sample_id':scene['sample_id'],'scene_id':scene['scene_id'],**effect})
    write_csv(OUT/'group_interventions.csv',group); write_csv(OUT/'reliability_interventions.csv',reliability_rows); write_csv(OUT/'single_channel.csv',single)
    complete={**progress,'status':'complete','completed_scenes':30,'group_forwards':len(group),
              'reliability_forwards':len(reliability_rows),'single_channel_forwards':len(single),
              'sealed_test_used':False,'module_training_started':False}
    write_json(OUT/'completion.json',complete); write_json(OUT/'progress.json',complete)
    append_state('M4受控30场景原始诊断阶段完成',
                 f'- 预声明3层head0/25%组删除、最早层全24单通道删除及3层GT辅助可靠性/常数/全1/5打乱/5随机对照完成。30独立场景，共{forwards}次前向；原始逐场景JSON与三份CSV位于{OUT}。\n- 本条只确认执行完整；等待按场景配对汇总、图表和门槛判断。GT辅助不是可部署结果，不自动开始M5/M6。')


if __name__=='__main__':
    try: main()
    except BaseException as exc:
        if OUT.exists(): write_json(OUT/'failure.json',{'type':type(exc).__name__,'message':str(exc)})
        raise
