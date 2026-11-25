"""B0/B1: fixed factorial batch, exact resume, and loss/module gradient audit."""
import argparse,csv,json,os,random,shutil,subprocess,time,traceback
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import lpips
from common import build_model,load_checkpoint,pad_input,write_json,sha256
from rpsa_common import load_rows,sample_batch
from rpsa_v3_common import setup,CHECKPOINT,image
from rpsa_v3_adapter import module_hash
from rpsa_v3_components import loss_terms as old_loss_terms
from rpsa_v4_common import *
from rpsa_v4_model import make_model,cycle_loss

WEIGHTS={'clean':1.,'rain':.50,'unc':.10,'cycle':.20,'edge':.05,'lpips':.02}
MODULES=['delta','rain','structure','r_head','u_head','query']
CUT={'C10','C11','CM1','CD1'}


def terms(model,x,y,pred,metric,condition):
    _,parts=old_loss_terms(model,x,y,pred,metric)
    parts['cycle']=cycle_loss(pred,model.adapter.outputs['r2'],x,condition in CUT)
    return sum(WEIGHTS[k]*v for k,v in parts.items()),parts


def counts(model):
    items=[(n,p) for n,p in model.adapter.named_parameters() if not n.startswith('base.')]
    return {'registered_new':sum(p.numel() for n,p in items),'trainable_new':sum(p.numel() for n,p in items if p.requires_grad),
            'parameters_with_grad':sum(p.numel() for n,p in items if p.grad is not None),
            'elements_with_nonzero_grad':sum(int((p.grad!=0).sum()) for n,p in items if p.grad is not None),
            'u_hat_row_nonzero_grad':int((model.adapter.rain.proj.weight.grad[1]!=0).sum()) if model.adapter.rain.proj.weight.grad is not None else 0}


def norm(grads):
    vals=[g.detach().square().sum() for g in grads if g is not None]
    return float(torch.stack(vals).sum().sqrt()) if vals else 0.


def module_gradients(model):
    result={}
    for m in MODULES:
        params=list(getattr(model.adapter,m).parameters())
        result[m+'_gradient']=norm([p.grad for p in params])
        result[m+'_gradient_elements']=sum(int((p.grad!=0).sum()) for p in params if p.grad is not None)
    return result


def distributions(model):
    o=model.adapter.outputs;g=o['g'].detach();r=o['raw_g'].detach();out={}
    for j,name in enumerate(['bg','rain','x']):
        z=g[:,j:j+1];d=o['pieces'][j].detach()
        out.update({name+'_gate_mean':float(z.mean()),name+'_gate_min':float(z.min()),name+'_gate_max':float(z.max()),
            name+'_gate_spatial_variance':float(z.var((-2,-1),unbiased=False).mean()),
            name+'_raw_gate_spatial_variance':float(r[:,j:j+1].var((-2,-1),unbiased=False).mean()),
            name+'_write_rms':float((z*d).square().mean().sqrt()),name+'_ungated_rms':float(d.square().mean().sqrt())})
    out.update(model.adapter.stats)
    return out


def loss_audit(model,parts,step):
    named=[(n,p) for n,p in model.adapter.named_parameters() if p.requires_grad and not n.startswith('base.')]
    names=[n for n,p in named];params=[p for n,p in named];rows=[];delta={}
    for loss,value in parts.items():
        gs=torch.autograd.grad(WEIGHTS[loss]*value,params,retain_graph=True,allow_unused=True)
        row={'step':step,'loss':loss,'weighted_loss':float(WEIGHTS[loss]*value),'total_gradient':norm(gs)}
        for m in MODULES:row[m+'_gradient']=norm([g for n,g in zip(names,gs) if n.startswith(m+'.')])
        delta[loss]=torch.cat([g.flatten() for n,g in zip(names,gs) if n.startswith('delta.') and g is not None]) if any(n.startswith('delta.') and g is not None for n,g in zip(names,gs)) else None
        if loss=='cycle' and model.adapter.condition in CUT:
            assert row['delta_gradient']==0 and row['query_gradient']==0
            assert row['r_head_gradient']>0
        rows.append(row)
    if delta['clean'] is not None and delta['cycle'] is not None:
        cosine=float(F.cosine_similarity(delta['clean'][None],delta['cycle'][None]))
    else:cosine=None
    for row in rows:row['clean_cycle_delta_cosine']=cosine
    return rows


def common_hash(model):return module_hash([(n,p) for n,p in model.new_items() if not n.startswith('query.')])


def b0():
    if not (RUN/'A3/summary.json').exists():raise ValueError('A0-A3 must complete before B0')
    out=RUN/'B0';out.mkdir(exist_ok=False);_,_,train,dev=load_rows();results=[]
    metric=lpips.LPIPS(net='alex',version='0.1').cuda().eval().requires_grad_(False)
    base=build_model(seed=None).cuda().eval().requires_grad_(False);load_checkpoint(base,CHECKPOINT)
    for seed in SEEDS:
      hashes=set();queryhashes=set()
      for c in CONDITIONS:
        setup(seed);m=make_model(c,seed).cuda().train();m.adapter.collect=True
        x,y=sample_batch(train,8,128,random.Random(seed));x=x.cuda();y=y.cuda()
        pred=m(x);common=common_hash(m);query=module_hash(m.adapter.query.state_dict().items());hashes.add(common);queryhashes.add(query)
        maximum=float((pred-base(x)).abs().max());g=m.adapter.outputs['g']
        assert torch.equal(g,torch.ones_like(g)) and maximum<=1e-6
        loss,parts=terms(m,x,y,pred,metric,c);audit=loss_audit(m,parts,0);loss.backward()
        counts0=counts(m);backbone_ok=all(p.grad is None for p in m.base.parameters() if not p.requires_grad)
        first_q=norm([p.grad for p in m.adapter.query.parameters()]);assert first_q==0
        m.eval()
        with torch.inference_mode():
            xp,_=pad_input(image(dev[0],'input').cuda());full=float((m(xp)-base(xp)).abs().max());assert full<=1e-6
        results.append({'seed':seed,'condition':c,'common_initial_hash':common,'query_initial_hash':query,
            'backbone_hash':module_hash(m.backbone_items()),'batch8_step0_max_abs':maximum,'full_step0_max_abs':full,
            'backbone_no_grad':backbone_ok,'query_step0_gradient':first_q,**counts0,
            'losses':{k:float(v) for k,v in parts.items()},'gradient_audit':audit})
        del m;torch.cuda.empty_cache()
      assert len(hashes)==1 and len(queryhashes)==1
    assert len({z['common_initial_hash'] for z in results})==2
    summary={'status':'pass','checks':results,'all_initial_hashes_match_within_seed':True,
        'seeds_have_different_new_initializations':True,'optimizer_updates':0,'sealed_test_used':False,
        'note':'u_hat unused output row has zero element gradients; registered/trainable and actual gradients reported separately',
        'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()}
    write_json(out/'summary.json',summary);shutil.copy2(out/'summary.json',DOC/'B0_summary.json')
    state('B0 修正模型工程验收完成','- 6条件×2seed全部完成batch8和完整dev图step0恒等；同seed共同模块及Query初值一致，两seed共同模块hash不同。Query头独立RNG初始化，不扰动原模块初值/采样流。\n- cycle cut前向值不变，直接delta/Query梯度为0，r_head梯度非零；r2/u2均从未门控O_rain计算。逐项梯度与注册/可训练/实际有梯度参数计数已保存。\n- 允许按预先随机化run_matrix执行6000更新，不依据dev改变矩阵或训练参数。')
    print('B0 PASS',flush=True)


def save_state(path,m,opt,sched,step,rng,initial,backbone,logs,audits):
    payload={'state':m.state_dict(),'optimizer':opt.state_dict(),'scheduler':sched.state_dict(),'step':step,
        'new_initial_hash':initial,'new_final_hash':module_hash(m.new_items()),'common_initial_hash':common_hash_initial,
        'backbone_initial_hash':backbone,'backbone_final_hash':module_hash(m.backbone_items()),
        'python_rng':random.getstate(),'sample_rng':rng.getstate(),'numpy_rng':np.random.get_state(),
        'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'logs':logs,'audits':audits}
    tmp=path.with_suffix('.tmp');torch.save(payload,tmp);tmp.replace(path)


def train_one(c,seed,train,metric):
    global common_hash_initial
    out=RUN/'B1'/str(seed)/c;out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():
        assert json.loads((out/'summary.json').read_text())['updates']==500
        print('skip complete',seed,c,flush=True);return
    setup(seed);m=make_model(c,seed).cuda().train();m.adapter.collect=True
    initial=module_hash(m.new_items());common_hash_initial=common_hash(m);backbone=module_hash(m.backbone_items())
    b0s=json.loads((RUN/'B0/summary.json').read_text())['checks']
    assert common_hash_initial==next(z for z in b0s if z['seed']==seed and z['condition']==c)['common_initial_hash']
    params=[p for p in m.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=1e-4,betas=(.9,.999))
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=3000,eta_min=0)
    rng=random.Random(seed);startstep=0;logs=[];audits=[]
    if (out/'latest.pth').exists():
        ck=torch.load(out/'latest.pth',map_location='cpu',weights_only=False);m.load_state_dict(ck['state'],strict=True)
        assert ck['new_initial_hash']==initial and ck['common_initial_hash']==common_hash_initial
        opt.load_state_dict(ck['optimizer']);sched.load_state_dict(ck['scheduler']);startstep=ck['step'];logs=ck['logs'];audits=ck['audits']
        random.setstate(ck['python_rng']);rng.setstate(ck['sample_rng']);np.random.set_state(ck['numpy_rng']);torch.set_rng_state(ck['torch_rng']);torch.cuda.set_rng_state_all(ck['cuda_rng'])
        print('resume',seed,c,startstep,flush=True)
    else:
        torch.save({'new':dict(m.new_items()),'sample_rng':rng.getstate(),'torch_rng':torch.get_rng_state(),
             'cuda_rng':torch.cuda.get_rng_state_all(),'python_rng':random.getstate(),'numpy_rng':np.random.get_state()},out/'initial.pth')
        write_json(out/'receipt.json',{'seed':seed,'condition':c,'initial_hash':initial,'common_initial_hash':common_hash_initial,
             'backbone_initial_hash':backbone,'parameter_counts_at_init':counts(m),'protocol_sha256':sha256(RUN/'protocol.json'),
             'regions_sha256':sha256(RUN/'regions.json'),'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
             'source_hashes':{p.name:sha256(p) for p in Path('.').glob('rpsa_v4*.py')},'sealed_test_used':False})
    start=time.monotonic()
    for step in range(startstep+1,501):
        x,y=sample_batch(train,8,128,rng);data_hash=digest(x);x=x.cuda();y=y.cuda()
        opt.zero_grad(set_to_none=True);pred=m(x);loss,parts=terms(m,x,y,pred,metric,c)
        if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
        if step in (100,500):audits.extend(loss_audit(m,parts,step))
        loss.backward();grads=module_gradients(m)
        if step in (100,500):stats=distributions(m)
        else:stats={}
        raw_norm=float(torch.nn.utils.clip_grad_norm_(params,.01));clip=min(1.,.01/(raw_norm+1e-6))
        if not np.isfinite(raw_norm):raise ValueError('Nonfinite gradient')
        if c in CUT and step in (100,500):assert all(z['delta_gradient']==z['query_gradient']==0 for z in audits if z['step']==step and z['loss']=='cycle')
        lr=opt.param_groups[0]['lr'];opt.step();sched.step()
        logs.append({'update':step,'loss':float(loss),'lr_used':lr,'lr_next':opt.param_groups[0]['lr'],
            'gradient_before_clip':raw_norm,'clip_coefficient':clip,'sample_batch_sha256':data_hash,
            **{k:float(v) for k,v in parts.items()},**grads,**stats})
        if step%50==0:
            save_state(out/'latest.pth',m,opt,sched,step,rng,initial,backbone,logs,audits)
            csv_union(out/'training.csv',logs);csv_union(out/'loss_gradients.csv',audits)
            write_json(RUN/'B1/progress.json',{'seed':seed,'condition':c,'step':step,'updates_each':500,'total_cap':6000,'sealed_test_used':False})
            print('B1',seed,c,step,'loss',float(loss),flush=True)
    if module_hash(m.backbone_items())!=backbone:raise ValueError('Backbone changed')
    if not (out/'latest.pth').exists():raise ValueError('Missing resumable state')
    shutil.copy2(out/'latest.pth',out/'final.pth')
    summary={'status':'complete','updates':500,'seed':seed,'condition':c,'new_initial_hash':initial,
         'new_final_hash':module_hash(m.new_items()),'common_initial_hash':common_hash_initial,
         'backbone_initial_hash':backbone,'backbone_final_hash':module_hash(m.backbone_items()),
         'parameters_at_final':counts(m),'elapsed_this_resume_seconds':time.monotonic()-start,
         'final_checkpoint_sha256':sha256(out/'final.pth'),'finite':True,'sealed_test_used':False,
         'query_active_post_delta':any(z['query_gradient']>0 for z in logs) if c not in ('C00','C10') else None}
    if c not in ('C00','C10'):assert summary['query_active_post_delta']
    write_json(out/'summary.json',summary)
    state(f'B1 seed {seed} / {c} 完成',f"- 固定500 updates完成，六项损失/逐模块梯度/clip系数/lr/采样hash已保存；100/500步逐项梯度和门分布审计完成。\n- 骨干hash初末一致；终点checkpoint SHA256 `{summary['final_checkpoint_sha256']}`；未按dev选时间点、未读取sealed test。")
    del m;torch.cuda.empty_cache()


def b1():
    assert json.loads((RUN/'B0/summary.json').read_text())['status']=='pass'
    _,_,train,_=load_rows();metric=lpips.LPIPS(net='alex',version='0.1').cuda().eval().requires_grad_(False)
    matrix=list(csv.DictReader((RUN/'run_matrix.csv').open()))
    for row in matrix:train_one(row['condition'],int(row['seed']),train,metric)
    # All six conditions must have exactly the same minibatches for each seed.
    summaries=[]
    for seed in SEEDS:
      streams=set();initial=set()
      for c in CONDITIONS:
        path=RUN/'B1'/str(seed)/c
        rows=list(csv.DictReader((path/'training.csv').open()));assert len(rows)==500
        streams.add(tuple(z['sample_batch_sha256'] for z in rows));s=json.loads((path/'summary.json').read_text());initial.add(s['common_initial_hash']);summaries.append(s)
      assert len(streams)==1 and len(initial)==1
    write_json(RUN/'B1/summary.json',{'status':'complete','updates_total':6000,'all_matched_minibatches':True,
        'all_common_initializations_matched':True,'conditions':summaries,'sealed_test_used':False})
    shutil.copy2(RUN/'B1/summary.json',DOC/'B1_summary.json')
    state('B1 固定矩阵训练全部完成','- 6条件×2seed×500 updates，总计6000更新；每seed内500个batch的像素hash序列逐个相同，所有共同模块初始化hash一致。\n- 全部骨干冻结、有限值检查、终点与完整恢复状态已保存。继续B2完整180对评价及Query同权重控制，不追加训练。')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['B0','B1']);args=ap.parse_args();setup(20261124)
    try:{'B0':b0,'B1':b1}[args.stage]()
    except BaseException:
        write_json(RUN/(args.stage+'_failure.json'),{'traceback':traceback.format_exc(),'sealed_test_used':False});raise
if __name__=='__main__':main()
