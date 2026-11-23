"""Assemble staged RPSA v3 evidence without treating invalid runs as results."""
import hashlib,json,subprocess
from pathlib import Path
from common import write_json,sha256
from rpsa_v3_common import RUN,OLD,CHECKPOINT,ROOT,SEED
from rpsa_v3_components import VALID


def fnum(v):return f'{v:.8g}'
def load(path):return json.loads(Path(path).read_text())

def main():
    v0=load(RUN/'V0/summary.json');v1=load(RUN/'V1/summary.json');v2=load(RUN/'V2/summary.json');v3=load(RUN/'V3_raw/summary.json');v4=load(VALID/'endpoint/summary.json'); final_keys=load(VALID/'final_keys/summary.json')
    states={'V0':v0['judgment'],'V1':v1['judgment'],'V2':v2['judgment'],'V3':v3['judgment'],'V4':v4['judgment'],'V5':'not_executed'}
    if v4['judgment']=='pass':
        category='V4通过，V5尚待执行；不得当作方法成功'
    else:
        category='第3类：key选择通过，分支干预失败；选择器有统计方向，未建立改善特征/输出的完整证据'
    invalid=[]
    for directory in sorted(RUN.glob('*')):
        if directory.is_dir() and ('invalid' in directory.name.lower() or (directory/'INVALIDATED.json').exists()):
            invalid.append({'path':str(directory),'markers':[str(p) for p in directory.glob('*json') if p.name in ['failure.json','INVALIDATED.json']]})
    # Index evidence and code/data provenance; checkpoints remain on the data disk.
    commits=subprocess.check_output(['git','log','--format=%H %s','a738a13..HEAD'],text=True).splitlines()
    index={'stage_judgments':states,'classification':category,'latest_code_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
           'code_commits':commits,'checkpoint_sha256':sha256(CHECKPOINT),
           'manifest_sha256':sha256(ROOT/'manifests/rain200l_v1/pairs.jsonl'),
           'protocol_sha256':sha256(RUN/'protocol.json'),'gradient_audit':str(VALID/'gradient_audit'),'final_key_audit':str(VALID/'final_keys'),'stages':{s:str(p) for s,p in [('V0',RUN/'V0'),('V1',RUN/'V1'),('V2',RUN/'V2'),('V3',RUN/'V3_raw'),('V4',VALID)]},
           'invalid_or_failed_runs':invalid,'not_executed':['V5 (unless V4 gate passes)','long training','efficiency','sealed test'],
           'sealed_test_used':False,'sealed_test_images_read':0,'warning_notes':['Torchvision pretrained/weights deprecation warnings are retained in logs','cuDNN plan fallback warning filtered; FP32/TF32 off throughout'],
           'inference_grid':'Prior metrics use locked padded grid; restoration metrics crop original image; Oracle is dev-only endpoint substitution'}
    write_json(RUN/'evidence_index.json',index)
    lines=['# RPSA v3 分阶段执行报告','',f'结论：{category}。','',
           '| 阶段 | 判断 |','|---|---|']+[f'| {k} | {v} |' for k,v in states.items()]
    lines+=['','## 固定边界','',f'- AST-v2 checkpoint SHA256：`{sha256(CHECKPOINT)}`。',
            f'- manifest SHA256：`{index["manifest_sha256"]}`；1620 train/270 scene、180 dev/30 scene。',
            '- 所有区间重采样 clean scene 10,000 次；六雨版本先场景内均值。FP32、TF32关闭；sealed test读取数0。',
            '- 完整协议：`revision/RPSA_v3_20261120/protocol.json`；证据索引：`'+str(RUN/'evidence_index.json')+'`。',
            '', '## V0/V1：逐图残差','',
            f'- V0：450个GT配对像素一致；旧预测器 rho={fnum(v0["rho_r"])}、top20={fnum(v0["hit20_r"])}；GT残差跨雨rho={fnum(v0["gt_residual_spearman"]["mean"])}。',
            '- V1不训练旧预测器。残差预测：']
    for k in ['spearman','pearson','mae','hit10','hit20','hit30','calibration_error10']:
        z=v1['bootstrap']['r/predictor'][k]
        lines.append(f'  - {k}: {fnum(z["mean"])}，scene 95% CI [{fnum(z["lo95"])}, {fnum(z["hi95"])}]。')
    lines+=['- u_hat按v3规范的归一化/clipping目标评分；旧训练用未归一化std，故排序和校准结论分开。']
    for k in ['spearman','mae','calibration_error10']:
        z=v1['bootstrap']['u/predictor'][k];lines.append(f'  - u {k}: {fnum(z["mean"])}。')
    lines+=['','## V2：独立稳定结构','',
            f'- train-only全像素 tau_s={load(RUN/"V2/thresholds.json")["tau_s"]}；head为98参数，500 updates。',
            f'- fidelity rho={fnum(v2["means"]["spearman"])}，跨雨rho={fnum(v2["cross_rain_mean"])}，GT上限1.0；top20={fnum(v2["means"]["hit20"])}。',
            '- 独立block-shuffle为跨雨空间null；共享相同置换保持跨雨相关性，作为不变性敏感性对照单列，不混为null。',
            '- 方差、梯度能量、中心化高频能量比对照完整保存在V2 CSV；主干hash前后一致。',
            '','## V3：key选择','',
            '- 逐window/head CSV（gzip）、全部query的uint8 key集合、逐图/逐pair/逐scene CSV均保存于 `'+str(RUN/'V3_raw')+'`。',
            '- 两分支对随机/sim/shuffle增量采用scene配对bootstrap；K=24、4 corners、全部query，记录K最小/最大、重复率、熵。']
    for k,z in v3['contrast_bootstrap'].items():lines.append(f'- {k}：{fnum(z["mean"])}，95% CI [{fnum(z["lo95"])}, {fnum(z["hi95"])}]。')
    lines+=['','## V4：冻结骨干分支干预','',
            '- 有效运行仅为`V4_valid/`；T1–T5均从相同权重与随机初始化开始、每组28,332新增参数，500 updates，128patch/batch8，lr1e-4/clip.01，锁定六项损失。',
            '- 直接终点干预使用同一T2 checkpoint；T3/T4/T5训练对照与T2终点shuffle/no-bg/no-rain干预分开报告。',
            '- T6仅dev终点Oracle替换，不训练dev、不作为部署结果。',
            '', '| 条件 | LPIPS | PSNR | SSIM | MSE |', '|---|---:|---:|---:|---:|']
    for cond in ['T0','T1','T2','T3','T4','T5','T6_oracle']:
        z=v4['bootstrap'][cond]
        lines.append('| '+cond+' | '+' | '.join(fnum(z[k]['mean']) for k in ['lpips','psnr','ssim','mse'])+' |')
    lines+=['','V4门槛逐项：','']+[f'- `{k}`：{v}。' for k,v in v4['checks'].items()]
    lines+=['','直接输出MAE（相对T2；T0/T1/T3/T4/T5为独立训练对照，T2_*与T6_oracle为同一T2权重干预）：','']
    for k,z in v4['output_mae_bootstrap'].items():lines.append(f'- {k}：{fnum(z["mean"])}，scene 95% CI [{fnum(z["lo95"])}, {fnum(z["hi95"])}]。')
    lines+=['','区域配对差（MSE）：','']
    for k,z in v4['region_contrasts'].items():lines.append(f'- {k}：{fnum(z["mean"])}，95% CI [{fnum(z["lo95"])}, {fnum(z["hi95"])}]。')
    lines+=['','终点key增量（同一最终T2，配对scene bootstrap）：','']
    for branch, table in final_keys['contrast_bootstrap'].items():
        for key,z in table.items():lines.append(f'- {branch} {key}：{fnum(z["mean"])}，95% CI [{fnum(z["lo95"])}, {fnum(z["hi95"])}]。')
    lines+=['- 初始/终点全部参数hash、分支激活RMS和梯度见 `'+str(VALID/'gradient_audit/initial_final_gradients.csv')+'`；完整逐更新日志在T1–T5目录。',
            '- 低雨区MSE虽有小幅下降，高雨区与结构区均未达到预声明改善；关闭相应分支反而改善目标区误差，方向与预声明机制相反。',
            '', '## 失效运行与未执行项','',
            '- 首次V0_V2混跑、历次V3实现失败以及旧V4不匹配损失/未规范LPIPS的训练与评估均保留并作废；这些数字不参与上述阶段判断。',
            '- 旧V4所有checkpoint整体无效；正式V4没有继承它们。旧入口已禁止执行。',
            '- 完整失败/中止目录在evidence_index.json，原始traceback、收据及INVALIDATED.json保留。',
            '- 只保留当前有效阶段结果，不将局部fidelity、key选择、梯度或中间通过写成方法质量收益。',
            '- V5、长训、效率和sealed test尚未执行；若V4失败，停止当前版本，不更改K/window/lambda/loss挽救。','']
    text='\n'.join(lines)
    (RUN/'RPSA_v3_report.md').write_text(text)
    review=Path('/root/autodl-fs/adaptive_transformer/revision/RPSA_v3执行报告_20261123.md');review.write_text(text)
    import shutil
    small=review.parent/'RPSA_v3_20261120'
    for name in ['protocol.json','constructs.json','comparison_matrix.csv','stop_rules.md','metric_audit.md','evidence_index.json']:
        shutil.copy2(RUN/name,small/name)
    shutil.copy2(VALID/'final_keys/summary.json',small/'V4_final_keys_summary.json')
    shutil.copy2(VALID/'gradient_audit/initial_final_gradients.csv',small/'V4_initial_final_gradients.csv')
    hashes={}
    for c in ['T1','T2','T3','T4','T5']:
        hashes[c]=load(VALID/c/'summary.json')
        hashes[c]['checkpoint_file_sha256']=sha256(VALID/c/'final.pth')
    write_json(RUN/'parameter_hashes.json',hashes)
    shutil.copy2(RUN/'parameter_hashes.json',small/'parameter_hashes.json')
    for stage,path in [('V0',RUN/'V0'),('V1',RUN/'V1'),('V2',RUN/'V2'),('V3',RUN/'V3_raw'),('V4',VALID/'endpoint')]:
        shutil.copy2(path/'summary.json',small/(stage+'_summary.json'))
    print(json.dumps(states),flush=True)
if __name__=='__main__':main()
