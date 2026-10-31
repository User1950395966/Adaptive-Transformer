"""Robustness report: paired heads/rain versions remain n=30 scenes."""
import csv
import json
import os
from pathlib import Path

import numpy as np

from common import ROOT, sha256, write_json
from summarize_controlled import describe, strategy_value

os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'cache/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FIRST=ROOT/'runs/m4_controlled_v1'
RUN=ROOT/'runs/m4_confirmation_v2'
DOCS=Path('/root/autodl-fs/adaptive_transformer')


def interval(record,scale=1):
    return f"{record['mean']*scale:.5f} [{record['ci95'][0]*scale:.5f}, {record['ci95'][1]*scale:.5f}]"


def main():
    completion=json.loads((RUN/'completion.json').read_text());assert completion['status']=='complete'
    scenes=[json.loads(p.read_text()) for p in sorted(RUN.glob('scene_*.json'))]
    first={s['scene_id']:s for s in [json.loads(p.read_text()) for p in sorted(FIRST.glob('scene_*.json'))]}
    assert len(scenes)==len(first)==30
    layer='decoder_level3.0.attn'
    summary={'independent_scenes':30,'repeated_measurements':'two rain versions, two heads; n never120',
             'config_sha256':sha256(RUN/'config.json'),'cells':{},'calibration':{},'single_channel':{},
             'sealed_test_used':False,'M5_or_M6_training_started':False,
             'statistics':'10000 scene-paired bootstrap pointwise95%CI, descriptive, no multiplicity adjustment; mask repeats average within scene'}
    group_rows=[];reliability_rows=[];single_rows=[]
    for scene in scenes:
        for key,target in (('group',group_rows),('reliability',reliability_rows),('single',single_rows)):
            for row in scene[key]:target.append({'scene_id':scene['scene_id'],**row})
    for filename,rows in (('group_interventions.csv',group_rows),('reliability_interventions.csv',reliability_rows),('single_channel.csv',single_rows)):
        with (RUN/filename).open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    for cell in ('v0_h0','v0_h1','v1_h0','v1_h1'):
        rows=[]
        for scene in scenes:
            rs=([r for r in first[scene['scene_id']]['group'] if r['layer']==layer] if cell=='v0_h0'
                else [r for r in scene['group'] if r['cell']==cell])
            assert len(rs)==16;rows.append(rs)
        means={strategy:{metric:describe([strategy_value(rs,strategy,metric) for rs in rows]) for metric in ('delta_mse','delta_psnr')}
               for strategy in ('h_top','h_bottom','u_top','u_bottom','a_top','a_bottom','random','amplitude_matched_random')}
        comparisons={}
        for a,b in [('h_top','h_bottom'),('u_top','u_bottom'),('a_top','a_bottom'),('h_top','amplitude_matched_random'),
                    ('u_top','a_top'),('u_bottom','a_bottom'),('h_bottom','a_bottom'),('u_bottom','random'),('a_bottom','random')]:
            comparisons[a+'_minus_'+b]=describe([strategy_value(rs,a,'delta_mse')-strategy_value(rs,b,'delta_mse') for rs in rows])
        # Less error after bottom deletion is the operational keep-high selection comparison.
        psnr_advantage=describe([strategy_value(rs,'u_bottom','delta_psnr')-strategy_value(rs,'a_bottom','delta_psnr') for rs in rows])
        summary['cells'][cell]={'effects':means,'delta_mse_comparisons':comparisons,'u_keep_high_minus_a_keep_high_psnr':psnr_advantage}
    for head in (0,1):
        correlations=[]
        for scene in scenes:
            record=(next(r for r in first[scene['scene_id']]['attention'] if r['layer']==layer)['single_channel_spearman'] if head==0
                    else next(r for r in scene['scores'] if r['cell']=='v0_h1')['single_spearman'])
            correlations.append(record)
        summary['single_channel'][f'head{head}']={key:describe([r[key] for r in correlations]) for key in ('h','u','a')}
        summary['single_channel'][f'head{head}']['u_minus_a']=describe([r['u']-r['a'] for r in correlations])
    layers=json.loads((FIRST/'config.json').read_text())['execution']['layers']
    for layer_name in layers:
        rows=[[r for r in s['reliability'] if r['layer']==layer_name] for s in scenes]
        assert all(len(rs)==8 for rs in rows)
        oracle=describe([strategy_value(rs,'oracle','delta_psnr') for rs in rows])
        advantage=describe([strategy_value(rs,'oracle','delta_psnr')-strategy_value(rs,'shuffle','delta_psnr') for rs in rows])
        summary['calibration'][layer_name]={'oracle_delta_psnr':oracle,'oracle_minus_shuffle_delta_psnr':advantage,
                                          'ones_maxabs':max(r['maxabs'] for rs in rows for r in rs if r['strategy']=='ones'),
                                          'constant_maxabs':max(r['maxabs'] for rs in rows for r in rs if r['strategy']=='constant')}
    stable_u=all(cell['u_keep_high_minus_a_keep_high_psnr']['ci95'][0]>0 for cell in summary['cells'].values())
    confirmed_calibration=[layer_name for layer_name,item in summary['calibration'].items()
                           if item['oracle_delta_psnr']['ci95'][0]>0 and item['oracle_minus_shuffle_delta_psnr']['ci95'][0]>0]
    summary['confirmed_positive_calibration_layers']=confirmed_calibration
    summary['u_keep_high_beats_amplitude_all_cells_descriptive_screen']=stable_u
    summary['decision']=('当前残差代理及单层Q/K校准未通过正收益门槛，不进入M5训练。保留负结果；' if not confirmed_calibration else '存在第二雨版本正校准，需与首轮跨版本一致性联合评估；')
    summary['decision']+=('u在四个cell均超过幅值，仍需检查实际效应量。' if stable_u else 'u相对幅值的保高选择优势未跨head/雨版本稳定成立，不能宣称可靠性引导稀疏优势。')
    write_json(RUN/'summary.json',summary)
    fig,axes=plt.subplots(1,2,figsize=(10,3.8),constrained_layout=True)
    for j,(cell,item) in enumerate(summary['cells'].items()):
        r=item['u_keep_high_minus_a_keep_high_psnr'];mean=r['mean'];lo,hi=r['ci95']
        axes[0].errorbar(j,mean,yerr=[[mean-lo],[hi-mean]],fmt='o',capsize=4)
    axes[0].set_xticks(range(4),list(summary['cells']));axes[0].set_ylabel('Keep-high u minus amplitude PSNR (dB)')
    for j,(layer_name,item) in enumerate(summary['calibration'].items()):
        r=item['oracle_delta_psnr'];mean=r['mean'];lo,hi=r['ci95']
        axes[1].errorbar(j,mean,yerr=[[mean-lo],[hi-mean]],fmt='o',capsize=4)
    axes[1].set_xticks(range(3),['early','middle','late']);axes[1].set_ylabel('Second-rain oracle PSNR change (dB)')
    for ax in axes:ax.axhline(0,color='gray',linewidth=.8);ax.grid(alpha=.2)
    fig.savefig(RUN/'confirmation.pdf');fig.savefig(RUN/'confirmation.png',dpi=160);plt.close(fig)
    lines=['# M4第二head与另一雨版本复核（2026-10-31）','',
           '本轮在首轮30场景/三层诊断之后，按新配置`configs/diagnostic_confirmation_v1.json`事先固定复核范围。沿用相同best权重、残差代理、训练集p95、注入位置、r_min和25%删除，不搜索新代理。目标是检验首轮弱选择差异和校准负结果能否跨head/雨版本重复，不能把本轮称为事先未看首轮的独立验证。','',
           '每场景取原始最小、第二小雨ID（同clean），最早decoder层补head1原雨及head0/head1第二雨的16种组删除；原雨head1补全部24键删除。第二雨在三层分别测试ones/constant/oracle/5空间打乱。第二雨及head仍是同30场景内重复观测，独立n=30。共3060次前向，未追加训练，封存测试未打开。','',
           '## 选择复核','',
           'v0/v1为第一/第二雨版本，h0/h1为head编号；各cell只在decoder_level3.0.attn。保高u/幅值比较采用删除各自最低25%（保留最高75%），避免只凭“删高分有害”宣称实际选择更好。下表为均值及场景配对bootstrap点态95%区间，无多重比较校正。','',
           '| cell | h高−h低 ΔMSE×10⁻⁶ | u高−u低 ΔMSE×10⁻⁶ | a高−a低 ΔMSE×10⁻⁶ | 保高u−保高a ΔPSNR |','|---|---:|---:|---:|---:|']
    for cell,item in summary['cells'].items():
        c=item['delta_mse_comparisons'];lines.append('| '+cell+' | '+' | '.join(interval(c[k],1e6) for k in ('h_top_minus_h_bottom','u_top_minus_u_bottom','a_top_minus_a_bottom'))+' | '+interval(item['u_keep_high_minus_a_keep_high_psnr'])+' |')
    lines.extend(['','单键删除Spearman（各场景内24键相关，再对场景均值）：','',
                  '| head | h | u | a | 配对u−a |','|---|---:|---:|---:|---:|'])
    for head,record in summary['single_channel'].items():lines.append('| '+head+' | '+' | '.join(interval(record[key]) for key in ('h','u','a','u_minus_a'))+' |')
    lines.extend(['','## 校准复核','',
                  '| 层 | 第二雨oracle ΔPSNR | 改善场景数 | oracle−打乱 ΔPSNR |','|---|---:|---:|---:|'])
    for layer_name,item in summary['calibration'].items():
        lines.append(f"| {layer_name} | {interval(item['oracle_delta_psnr'])} | {item['oracle_delta_psnr']['positive_scenes']}/30 | {interval(item['oracle_minus_shuffle_delta_psnr'])} |")
    lines.extend(['','## 判断与下一步','',summary['decision'],'',
                  'M4已完成受控30场景三层初诊、最早层两个head/两个雨版本选择复核、两个head单键排名及两个雨版本三层GT辅助校准。尚无M5可靠性模块、M6稀疏微调、官方SPAD完整复现或最终测试结论。单训练seed、最早层两个head、单删除比例、单代理/强度/注入范围，限制外推；其余层head、可控局部雨、其他归一化或训练联合适应均未验证。', '',
                  '后续有限诊断应先构造同clean的局部退化对照、固定雨层参数和区域误差，检验是否存在仅在局部污染时的匹配校准空间；不通过后继续收缩假设。若转向纯幅值/贡献稀疏对照，应单列为研究方向调整，保留幅值强基线与匹配训练预算，不包装成已成立的可靠性方法。', '',
                  f"耗时{completion['wall_seconds']/60:.2f}分钟，峰值allocated/reserved={completion['peak_allocated_bytes']/2**30:.3f}/{completion['peak_reserved_bytes']/2**30:.3f}GiB。所有capture/ones/constant检查通过；原始逐场景JSON、三份CSV、summary.json和确认图PDF/PNG保存在`{RUN}`。首轮报告见同目录`受控基线与M4诊断报告_2026-10-31.md`。"])
    report='\n'.join(lines)+'\n';(RUN/'confirmation_report.md').write_text(report);(DOCS/'M4复核与阶段判断_2026-10-31.md').write_text(report)
    with (DOCS/'Project_State.md').open('a') as f:
        f.write('\n## 2026-10-31｜M4第二head/第二雨版本配对复核与阶段判断完成\n\n'
                f"- 最早层两个head/两个雨版本组删除复核、head1单通道及第二雨三层GT校准完成，3060次前向。合计本轮首诊+复核6519次；同clean重复观测仍以30独立场景汇总。\n- 判断：{summary['decision']}\n- 报告本目录`M4复核与阶段判断_2026-10-31.md`，原始证据`{RUN}`。没有新增方法训练或测试集使用。\n- 下一项预备为受控局部退化可行性诊断；尚未执行，不把局部假设或方向调整写成方法已成立。\n")
    print(json.dumps({'decision':summary['decision'],'keep_high_u_minus_a_psnr':{cell:item['u_keep_high_minus_a_keep_high_psnr'] for cell,item in summary['cells'].items()},'calibration':summary['calibration']},indent=2))


if __name__=='__main__':main()
