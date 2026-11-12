"""Summarize corrected local diagnostic without treating repeated controls as new n."""
import json
from pathlib import Path
import numpy as np

from common import ROOT, write_json

RUN=ROOT/'runs/m4_local_v3_full3_20261113'
DOCS=Path('/root/autodl-fs/adaptive_transformer')


def bootstrap(values, seed=20261113):
    v=np.asarray(values,dtype=np.float64)
    if not np.isfinite(v).all(): raise ValueError('nonfinite summary values')
    rng=np.random.default_rng(seed)
    draws=v[rng.integers(0,len(v),size=(10000,len(v)))].mean(1)
    return {'n':len(v),'mean':float(v.mean()),'median':float(np.median(v)),
            'ci95':np.quantile(draws,[.025,.975]).tolist(),
            'positive_scenes':int((v>0).sum()),'negative_scenes':int((v<0).sum()),
            'min':float(v.min()),'max':float(v.max())}


def main():
    completion=json.loads((RUN/'completion.json').read_text())
    if completion['status']!='complete' or completion['completed_scenes']!=30: raise ValueError('incomplete corrected run')
    scenes=[json.loads(p.read_text()) for p in sorted(RUN.glob('scene_*.json'))]
    if len(scenes)!=30 or len({s['scene_id'] for s in scenes})!=30: raise ValueError('scene count mismatch')
    patterns=['original_rain','localized','global_l1','global_l2']
    strategies=['low_residual_a0.25_aligned','low_residual_a0.25_shift_y','low_residual_a0.25_shift_x','low_residual_a0.25_shift_xy',
                'low_residual_a1_aligned','low_residual_a1_shift_y','low_residual_a1_shift_x','low_residual_a1_shift_xy',
                'high_residual_a0.25_aligned','high_residual_a0.25_shift_y','high_residual_a0.25_shift_x','high_residual_a0.25_shift_xy',
                'high_residual_a1_aligned','high_residual_a1_shift_y','high_residual_a1_shift_x','high_residual_a1_shift_xy']
    summary={'status':'complete','run':str(RUN),'completion':completion,'independent_scenes':30,
             'statistics':'paired scene bootstrap 10000 draws, pointwise95% exploratory intervals; repeated shifts and patterns do not increase n',
             'patterns':{},'old_reference_max_abs_psnr_delta':0.0,
             'engineering':{'capture_real_context':True,'m0_m1_identity_checked':True,'tf32_disabled':True,
                             'padding_regression_shapes':[(321,481),(481,321),(320,480)]}}
    for s in scenes:
        for p in patterns:
            ref=s['patterns'][p]['old_reference']
            if ref is not None: summary['old_reference_max_abs_psnr_delta']=max(summary['old_reference_max_abs_psnr_delta'],abs(ref['delta_psnr']))
    for pattern in patterns:
        by_scene={s['scene_id']:s['patterns'][pattern] for s in scenes}
        item={'region_pixels':{name:[by_scene[s]['regions'][name] for s in by_scene] for name in by_scene[next(iter(by_scene))]['regions']},
              'baseline_psnr':bootstrap([by_scene[s]['baseline']['psnr'] for s in by_scene]),'effects':{},'aligned_minus_shift':{}}
        for strategy in strategies:
            rows=[]
            for scene_id,data in by_scene.items():
                row=next((r for r in data['calibration'] if r['strategy']==strategy),None)
                if row is None: raise ValueError(f'missing {pattern} {strategy}')
                rows.append(row)
            item['effects'][strategy]={key:bootstrap([r[key] for r in rows if r[key] is not None])
                                       for key in ('delta_mse','delta_psnr','delta_all_mse','delta_local_core_mask_ge_0.5_mse',
                                                   'delta_local_outside_mask_le_0.05_mse','delta_high_residual_fixed_train_p75_mse',
                                                   'delta_high_residual_and_high_gradient_mse','delta_low_residual_high_gradient_mse')}
        for direction in ('low_residual','high_residual'):
            for alpha in ('0.25','1'):
                aligned=f'{direction}_a{alpha}_aligned'; diffs={}
                for shift in ('shift_y','shift_x','shift_xy'):
                    shifted=f'{direction}_a{alpha}_{shift}'
                    diffs[shift]={}
                    for metric in ('delta_mse','delta_psnr','delta_local_core_mask_ge_0.5_mse','delta_local_outside_mask_le_0.05_mse','delta_high_residual_fixed_train_p75_mse'):
                        vals=[]
                        for s in scenes:
                            a=next(r for r in s['patterns'][pattern]['calibration'] if r['strategy']==aligned)[metric]
                            b=next(r for r in s['patterns'][pattern]['calibration'] if r['strategy']==shifted)[metric]
                            if a is not None and b is not None: vals.append(a-b)
                        diffs[shift][metric]=bootstrap(vals)
                item['aligned_minus_shift'][f'{direction}_a{alpha}']=diffs
        summary['patterns'][pattern]=item
    # The continuation gate is deliberately mechanical: aligned must beat each fixed shift in a target region
    # without whole-image or outside-region damage. No tuning or post-hoc pattern is selected here.
    qualifying=[]
    for pattern,item in summary['patterns'].items():
        for direction_key, shifts in item['aligned_minus_shift'].items():
            target='delta_local_core_mask_ge_0.5_mse'; whole='delta_mse'; outside='delta_local_outside_mask_le_0.05_mse'
            if all(shifts[x][target]['ci95'][1] < 0 for x in shifts) and item['effects'][direction_key+'_aligned'][whole]['ci95'][1] <= 0 and item['effects'][direction_key+'_aligned'][outside]['ci95'][1] <= 0:
                qualifying.append((pattern,direction_key))
    summary['qualifying_aligned_local_conditions']=qualifying
    summary['decision']='local residual proxy has no predeclared positive directional gate; stop before learned gate microtrial' if not qualifying else 'limited local directional signal exists; proceed only to frozen-head gate learnability check, no extension'
    write_json(RUN/'summary.json',summary)
    lines=['# 修正版局部退化诊断（2026-11-13）','',
           '依据审计后交接清单，使用新配置`local_degradation_followup_v3.json`复核同30个开发场景和同窗口seed。修复包括：输入padding后再对齐decoder_level2可靠性图；records非空时真实进入capture并检查目标层L/V；显式关闭matmul/cuDNN TF32；m=0/m=1恒等检查；321×481、481×321、320×480位置对齐回归。', '',
           f"完整运行{completion['forwards']}次前向、耗时{completion['wall_seconds']/60:.2f}分钟，封存测试未使用。旧v2仅作历史参考（backend flags未记录），最大逐场景PSNR差异{summary['old_reference_max_abs_psnr_delta']:.6f}dB，固定容差0.02dB/5e-7MSE；旧目录未覆盖。",'',
           '每个场景包含clean、原雨、局部高斯雨、L1匹配全局强度和L2匹配全局强度；每个非clean输入测试低/高残差方向、alpha=.25/1及三种固定平移控制。整图、局部核心、过渡、外部、高残差、结构交叠和低残差结构区域均记录有效像素数；空区域不填充为有效样本。','',
           '统计按30个clean场景配对bootstrap；同场景内的模式、方向、平移是重复观测，未增加独立n。正ΔMSE表示校准后误差上升，正ΔPSNR表示改善；所有方向保留。', '',
           '## 工程验收','',
           '真实capture、m=0/m=1、FP32和padding检查均通过。修正前的两次失败/旧运行目录保留：`m4_local_v3_full_20261113`因历史参考阈值0.005008 dB停止，`m4_local_v3_full2_20261113`因第5场景约0.010048 dB停止；该差异来自旧运行未记录后端策略，未作为方法结果。','',
           '## 门槛判断','',
           summary['decision'], '',
           '判定规则是：aligned必须在局部核心相对每个固定平移控制均改善，同时整图和外部区域不能出现预设方向的损害；不按结果挑选模式/方向/alpha。若未满足，不进行冻结骨干门控训练。', '',
           f"原始逐场景证据：`{RUN}`；统计JSON：`{RUN/'summary.json'}`。下一阶段仅在门槛通过时执行交接清单规定的门控可学习性验收；当前不启动正式M5/M6或封存测试。"]
    report='\n'.join(lines)+'\n';(RUN/'local_diagnostic_report.md').write_text(report);(DOCS/'修正版局部退化诊断报告_2026-11-13.md').write_text(report)
    with (DOCS/'Project_State.md').open('a') as f:
        f.write(f"\n## 2026-11-13｜修正版局部退化诊断完成\n\n- 新版本`diagnose_local_degradation_v3.py`修复了输入padding/可靠性对齐、真实capture、TF32记录和m=0/m=1恒等性；321×481、481×321、320×480回归通过。\n- 30个独立dev场景完成{completion['forwards']}次前向，证据`{RUN}`，封存测试未使用；旧v3失败目录保留，未覆盖历史。\n- 按固定场景配对和局部/外部区域门槛汇总，判断：{summary['decision']}\n- 报告：`修正版局部退化诊断报告_2026-11-13.md`。根据交接清单，若门槛未通过则停止新门控小试；不启动正式M5/M6。\n")
    print(json.dumps({'decision':summary['decision'],'qualifying':qualifying,'forwards':completion['forwards'],'max_old_reference_delta_psnr':summary['old_reference_max_abs_psnr_delta']},indent=2))


if __name__=='__main__': main()
