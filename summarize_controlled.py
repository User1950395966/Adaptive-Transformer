"""Scene-paired summaries of frozen M4 runs, including null/negative effects."""
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path

import numpy as np

from common import ROOT, sha256, write_json

os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'cache/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RUN = ROOT/'runs/m4_controlled_v1'
DOCS = Path('/root/autodl-fs/adaptive_transformer')


def describe(values):
    values = np.asarray([v for v in values if v is not None], dtype=np.float64)
    if not len(values): return {'n':0,'mean':None,'ci95':None}
    assert np.isfinite(values).all()
    gen = np.random.default_rng(20261031)
    bootstrap = values[gen.integers(0,len(values),size=(10000,len(values)))].mean(1)
    return {'n':len(values),'mean':float(values.mean()),'median':float(np.median(values)),
            'ci95':np.quantile(bootstrap,[.025,.975]).tolist(),
            'positive_scenes':int((values>0).sum()),'negative_scenes':int((values<0).sum()),
            'min':float(values.min()),'max':float(values.max())}


def strategy_value(rows, strategy, metric):
    values = [r[metric] for r in rows if r['strategy']==strategy or
              (strategy in ('random','shuffle','amplitude_matched_random') and r['strategy'].startswith(strategy+'_'))]
    assert len(values)==(5 if strategy in ('random','shuffle','amplitude_matched_random') else 1)
    values=[v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def main():
    completion = json.loads((RUN/'completion.json').read_text())
    assert completion['status']=='complete' and completion['completed_scenes']==30
    scenes=[json.loads(p.read_text()) for p in sorted(RUN.glob('scene_*.json'))]
    assert len(scenes)==30 and len({s['scene_id'] for s in scenes})==30
    config=json.loads((RUN/'config.json').read_text())
    layers=config['execution']['layers']
    summary={'scope':'30 independent dev clean scenes, one rainy version each, 3 layers, head0; one training seed',
             'checkpoint_sha256':config['checkpoint']['sha256'], 'execution_sha256':config['execution_sha256'],
             'confidence_interval':'pointwise paired scene percentile bootstrap, 10000 draws; exploratory, no multiplicity correction; five masks averaged within scene',
             'layers':{}, 'completion':completion,'sealed_test_used':False,'module_training_started':False}
    strategies=['h_top','h_bottom','u_top','u_bottom','a_top','a_bottom','random','amplitude_matched_random']
    oracle_strategies=['ones','constant','oracle','shuffle','random']
    for layer in layers:
        group_rows=[[r for r in s['group'] if r['layer']==layer] for s in scenes]
        oracle_rows=[[r for r in s['reliability'] if r['layer']==layer] for s in scenes]
        stats=[next(r for r in s['attention'] if r['layer']==layer) for s in scenes]
        group={name:{metric:describe([strategy_value(rs,name,metric) for rs in group_rows])
                     for metric in ('delta_mse','delta_psnr','delta_rain_proxy_mse','delta_structure_proxy_mse','delta_low_rain_proxy_mse')}
               for name in strategies}
        comparisons={}
        for a,b in [('h_top','h_bottom'),('u_top','u_bottom'),('a_top','a_bottom'),
                    ('h_top','random'),('h_top','amplitude_matched_random'),('h_top','a_top'),('u_top','a_top')]:
            comparisons[a+'_minus_'+b]=describe([strategy_value(rs,a,'delta_mse')-strategy_value(rs,b,'delta_mse') for rs in group_rows])
        calibration={name:{metric:describe([strategy_value(rs,name,metric) for rs in oracle_rows])
                           for metric in ('delta_mse','delta_psnr','delta_rain_proxy_mse','delta_structure_proxy_mse','delta_low_rain_proxy_mse')}
                     for name in oracle_strategies}
        oracle_comparison={name:describe([strategy_value(rs,'oracle','delta_psnr')-strategy_value(rs,name,'delta_psnr') for rs in oracle_rows]) for name in ('shuffle','random')}
        item={'channels':stats[0]['channels'],'deleted_count':stats[0]['deleted'],
              'group':group,'paired_delta_mse_comparisons':comparisons,'calibration':calibration,
              'oracle_minus_control_delta_psnr':oracle_comparison,
              'A0_top25_mass':describe([r['A0_top25_mass'] for r in stats]),
              'u_top25_mass':describe([r['u_top25_mass'] for r in stats]),
              'B_negative_fraction':describe([r['B_negative_fraction'] for r in stats]),
              'score_vs_rain_proxy_energy_spearman':{key:describe([r['score_vs_rain_proxy_energy_spearman'][key] if r['score_vs_rain_proxy_energy_spearman'] else None for r in stats]) for key in ('h','u','a')},
              'ones_max_output_difference':max(r['maxabs_from_baseline'] for rs in oracle_rows for r in rs if r['strategy']=='ones'),
              'constant_max_output_difference':max(r['maxabs_from_baseline'] for rs in oracle_rows for r in rs if r['strategy']=='constant')}
        if layer==config['execution']['single_channel_layer']:
            item['single_channel_spearman']={key:describe([r['single_channel_spearman'][key] for r in stats]) for key in ('h','u','a')}
        summary['layers'][layer]=item
    # This descriptive screen cannot, alone, authorize a large trainable module.
    reliability_candidates=[layer for layer,item in summary['layers'].items()
                            if item['calibration']['oracle']['delta_psnr']['ci95'][0]>0
                            and item['oracle_minus_control_delta_psnr']['shuffle']['ci95'][0]>0
                            and item['oracle_minus_control_delta_psnr']['random']['ci95'][0]>0]
    summary['reliability_candidates_for_confirmation_only']=reliability_candidates
    summary['decision']='Confirm positive calibration on another head/rain version before M5 design' if reliability_candidates else 'This proxy/injection does not clear calibration gate; retain negative findings, do not start M5 reliability training'
    write_json(RUN/'summary.json',summary)
    fig,axes=plt.subplots(1,3,figsize=(14,4),constrained_layout=True)
    for ax,(layer,item) in zip(axes,summary['layers'].items()):
        for j,name in enumerate(strategies):
            values=[strategy_value([r for r in s['group'] if r['layer']==layer],name,'delta_mse')*1e6 for s in scenes]
            ax.scatter(np.full(len(values),j)+np.linspace(-.14,.14,len(values)),values,s=10,alpha=.55)
            ax.plot([j-.25,j+.25],[np.mean(values)]*2,color='black')
        ax.axhline(0,color='gray',linewidth=.8); ax.set_title(layer.replace('.0.attn',''))
        ax.set_xticks(range(len(strategies)),strategies,rotation=65,ha='right');ax.set_ylabel('Deletion change in RGB MSE (x 1e-6)')
        ax.grid(axis='y',alpha=.2)
    fig.savefig(RUN/'group_deletion.pdf');fig.savefig(RUN/'group_deletion.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),constrained_layout=True)
    for ax,(layer,item) in zip(axes,summary['layers'].items()):
        names=['oracle','shuffle','random']
        for j,name in enumerate(names):
            values=[strategy_value([r for r in s['reliability'] if r['layer']==layer],name,'delta_psnr') for s in scenes]
            ax.scatter(np.full(30,j)+np.linspace(-.15,.15,30),values,s=12,alpha=.6)
            ax.plot([j-.25,j+.25],[np.mean(values)]*2,color='black')
        ax.axhline(0,color='gray',linewidth=.8);ax.set_xticks(range(3),names)
        ax.set_title(layer.replace('.0.attn',''));ax.set_ylabel('Calibration change in RGB PSNR (dB)');ax.grid(axis='y',alpha=.2)
    fig.savefig(RUN/'oracle_calibration.pdf');fig.savefig(RUN/'oracle_calibration.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,3.5),constrained_layout=True)
    for ax,layer in zip(axes,layers):
        stats=[next(r for r in s['attention'] if r['layer']==layer) for s in scenes]
        for key in ('h','u','a'):
            curves=[]
            for r in stats:
                values=np.sort(r[key])[::-1];curves.append(np.r_[0,np.cumsum(values)/sum(values)])
            ax.plot(np.linspace(0,1,len(curves[0])),np.mean(curves,axis=0),label=key)
        ax.plot([0,1],[0,1],'--',color='gray');ax.set_title(layer.replace('.0.attn',''))
        ax.set(xlabel='Fraction of key channels',ylabel='Mean cumulative normalized score');ax.legend();ax.grid(alpha=.2)
    fig.savefig(RUN/'concentration.pdf');fig.savefig(RUN/'concentration.png',dpi=160);plt.close(fig)
    def interval(record,scale=1):
        return f"{record['mean']*scale:.4f} [{record['ci95'][0]*scale:.4f}, {record['ci95'][1]*scale:.4f}]"
    lines=['# 受控基线审查与M4诊断（2026-10-31）','',
           '受控Rain200L基线完成50000步，best第49000步；180对dev连续RGB PSNR/SSIM为38.531625/0.986257，输入PSNR25.316223。正式49970条更新连续、数值有限；末5000步面板净增0.00602 dB。抽查8场景及开发最差图，去雨可见且仍有雨纹残差，支持冻结诊断，不宣称完全收敛。','',
           '## 设计与执行','',
           f"best SHA256 `{config['checkpoint']['sha256']}`。执行配置`configs/diagnostic_execution_v1.json`在干预前固定；原预声明`diagnostic_followup_v1.json`不改。30个独立开发clean场景，每场景最小数值雨图ID，3个decoder首块、head0、删除25%键列，h/u/a最高/最低及5随机/5三档幅值匹配随机；没有重新归一化B。最早decoder层全部24键做单通道删除。",'',
           'GT辅助代理采用局部7×7 RGB绝对残差，按全部1620对训练图固定stride8取样、4096bin直方图p95归一化；先按图像规则padding，再area缩放到注意力层。仅同一层所有head的Q/K在空间L2归一化前注入；与全1、匹配均值常数、5次空间打乱及5次均匀随机图比较。打乱保留直方图，随机不匹配直方图。GT图仅可行性诊断，非可部署方法或数学最优上界。','',
           f"训练代理p75/p95={json.loads((RUN/'training_proxy_normalization.json').read_text())['p75']:.8f}/{json.loads((RUN/'training_proxy_normalization.json').read_text())['p95']:.8f}。组删除1440、单键720、可靠性1170，加基线/抓取/身份检查共{completion['forwards']}次前向；总耗时{completion['wall_seconds']/60:.2f}分钟，峰值allocated/reserved={completion['peak_allocated_bytes']/2**30:.3f}/{completion['peak_reserved_bytes']/2**30:.3f} GiB。首8阶段仅检查正确性和成本，未按其正负选择后续实验。",'',
           '全1、常数、只读抓取、rho1、mask/gather、B列/V行等价性均通过。主要误差为clamp后连续RGB、float64累积MSE及PSNR，保留负效应；补充雨残差/低残差/结构代理区域MSE。干预SSIM未计算，未把它与基线完整指标混用。','',
           '## 组删除与排名','',
           '下表为场景配对均值与点态95% bootstrap区间（10000次），单位ΔMSE×10⁻⁶；正值表示左侧策略删除更有害。每场景5掩码先平均，再以场景为单位；无多重比较校正，不能把探索区间当确认性检验。','',
           '| 层 | h高−h低 | u高−u低 | a高−a低 | h高−随机 | h高−幅值匹配 | h高−a高 | u高−a高 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for layer,item in summary['layers'].items():
        c=item['paired_delta_mse_comparisons']; keys=['h_top_minus_h_bottom','u_top_minus_u_bottom','a_top_minus_a_bottom','h_top_minus_random','h_top_minus_amplitude_matched_random','h_top_minus_a_top','u_top_minus_a_top']
        lines.append('| '+layer+' | '+' | '.join(interval(c[k],1e6) for k in keys)+' |')
    lines.extend(['','单通道Spearman（24键内排名相关，先每场景计算再汇总）：',''])
    single=summary['layers'][layers[0]]['single_channel_spearman']
    lines.append('；'.join(key+': '+interval(value) for key,value in single.items())+'。这些是路径删除依赖，受通道交互影响，不称真实因果贡献。')
    lines.extend(['','A0最高25%键质量均值：'+'；'.join(layer+f" {item['A0_top25_mass']['mean']:.4f}" for layer,item in summary['layers'].items())+'。u/a曲线各自归一化，不是注意力概率；最终B可带负值。','',
                  '## GT辅助可靠性','',
                  'ΔPSNR正值表示改善；同场景与控制相减。','',
                  '| 层 | oracle ΔPSNR | 改善场景数 | oracle−打乱 | oracle−随机 | 常数最大输出差 |','|---|---:|---:|---:|---:|---:|'])
    for layer,item in summary['layers'].items():
        oracle=item['calibration']['oracle']['delta_psnr']
        lines.append(f"| {layer} | {interval(oracle)} | {oracle['positive_scenes']}/30 | {interval(item['oracle_minus_control_delta_psnr']['shuffle'])} | {interval(item['oracle_minus_control_delta_psnr']['random'])} | {item['constant_max_output_difference']:.3g} |")
    lines.extend(['','## 阶段判断与下一步','',summary['decision'], '',
                  '本轮只覆盖单训练seed、每场景一个雨版本、每层head0的删除与单层全head校准，不代表所有head/预算/代理均无效或均有效；场景bootstrap不包含训练随机性的变异。其余雨版本、第二head、可控局部雨层和多删除比例属于后续确认；不使用最终测试来选择。官方SPAD全核验、来源/版本逐图对应和MATLAB指标完整交叉仍未完成。','',
                  f'原始证据：`{RUN}`，逐场景JSON、三份CSV、summary.json与三组PDF/PNG；基线曲线和样例：`{ROOT}/runs/m3_baseline_review_2026-10-31/`。封存测试未使用，未开始M5/M6模块训练。'])
    report='\n'.join(lines)+'\n'
    (RUN/'diagnostic_report.md').write_text(report)
    (DOCS/'受控基线与M4诊断报告_2026-10-31.md').write_text(report)
    with (DOCS/'Project_State.md').open('a') as f:
        f.write(f"\n## 2026-10-31｜M4受控诊断配对汇总与报告完成\n\n- 完成30独立开发场景、3层head0、25%删除及5随机/5幅值匹配控制；最早层单通道相关性与GT辅助可靠性/5打乱/5随机比较完成，{completion['forwards']}次前向；身份/预算检查通过。\n- 报告：本目录`受控基线与M4诊断报告_2026-10-31.md`，逐场景/逐策略证据`{RUN}`。以场景配对bootstrap，未将掩码重复当n。\n- 校准候选（只供确认）：{reliability_candidates}；判断：{summary['decision']}。\n- M4本轮预声明范围已完成，整体尚需第二head/其他雨版本/可控局部雨层确认。未启动M5/M6训练；封存测试未使用，官方SPAD完整核验和MATLAB仍待完成。\n")
    print(json.dumps({'decision':summary['decision'],'reliability_candidates':reliability_candidates,
                      'single_channel_spearman':single,
                      'oracle':{layer:item['calibration']['oracle']['delta_psnr'] for layer,item in summary['layers'].items()}},indent=2))


if __name__=='__main__': main()
