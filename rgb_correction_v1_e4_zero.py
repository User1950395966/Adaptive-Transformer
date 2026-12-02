"""Complete E4-0 preflight. Backward permitted, optimizer.step never called."""
from unittest.mock import patch
from rgb_correction_v1_e4_core import *
from rgb_correction_v1_e0 import metric_model
from rgb_correction_v1_e4_eval import input_predictions,evaluate_head
from rgb_correction_v1_e4_train import snapshot_slots
import rgb_correction_v1_core as oldcore
import rpsa_v3_common as priorcore


def validate_condition(cache,seed,label,condition,metric,stage='E4_0',parent=None):
    before_rng=rng_state();saved,head,opt,mapping=parent_state(seed,parent);parent_rng=rng_state();sch=schedule(seed)
    batch_step=saved['step']+1;desc=sch[batch_step]
    assert saved['next_batch'] is None or saved['next_batch']==desc
    initial=object_hash(head.state_dict());oi=object_hash(opt.state_dict())
    z,b,y,h=cache.batch(desc,condition);zero,b0,y0,h0=cache.batch(desc,('zero','zero'))
    assert torch.equal(z[:,:108],zero[:,:108]) and torch.equal(b,b0) and torch.equal(y,y0)
    assert object_hash(rng_state())==object_hash(parent_rng),'cache miss changes RNG'
    assert all(p.numel()>0 for p in head.parameters()) and sum(p.numel() for p in head.parameters())==22915
    with torch.no_grad():a=head(z);aa=head(zero)
    assert torch.equal(a,aa)
    # Reference slots from actual native cache arrays, independent transform expression.
    for d in desc:
        row=cache.allowed[d['sample_id']];full,_,_=cache.aligned(row,condition);reference=condition_slots(cache.get(row),cache.meta[row['sample_id']],cache.cal,condition)
        assert torch.equal(full[:,108:],reference),'route values do not match native prior reference'
    opt.zero_grad(set_to_none=True);c=head(z)[...,3:-3,3:-3];pre=b+c;loss=(pre-y).square().mean()/cache.cal['M0']+.10*metric(pre.clamp(0,1),y,normalize=True).mean()/cache.cal['P0'];loss.backward()
    gradients={}
    for j,(name,idx) in enumerate([('r',108),('s',109)]):
        g=head.first.weight.grad[:,idx];active=condition[j]!='zero'
        assert torch.isfinite(g).all()
        assert (float(g.norm())>0 and float(z[:,idx].norm())>0) if active else not g.any()
        gradients[name]={'active':active,'l2':float(g.norm()),'nnz':int(g.count_nonzero()),'max':float(g.abs().max()),'input_RMS':float(z[:,idx].square().mean().sqrt())}
    assert any(p is head.first.weight for group in opt.param_groups for p in group['params'])
    assert all(p.grad is None for model in [cache.model,cache.rain,cache.structure,metric] for p in model.parameters())
    assert object_hash(head.state_dict())==initial and object_hash(opt.state_dict())==oi
    opt.zero_grad(set_to_none=True);restore_rng(parent_rng)
    # Restore schema/state/next batch/output without an update.
    tmp=E4/stage/f'restore_{seed}_{label}.pth';tmp.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'head':head.state_dict(),'optimizer':opt.state_dict(),'rng':rng_state(),'next_batch':desc},tmp)
    fs=torch.load(tmp,map_location='cpu',weights_only=False);cl=CorrectionHead(seed).cuda();cl.load_state_dict(fs['head']);op=optimizer(cl);op.load_state_dict(fs['optimizer'])
    assert object_hash(op.state_dict())==oi and fs['next_batch']==sch[batch_step]
    with torch.no_grad():assert torch.equal(head(z),cl(z))
    restore_rng(fs['rng']);assert object_hash(rng_state())==object_hash(parent_rng)
    dest=E4/stage/f'route_{label}_{seed}.json'
    result={'status':'pass','condition':label,'seed':seed,'route':condition,'parameters':22915,'schema':[(n,list(p.shape),str(p.dtype)) for n,p in head.named_parameters()],
      'parent_step':saved['step'],'next_batch_step':batch_step,'next_batch_hash':object_hash(desc),
      'optimizer_mapping':mapping,'optimizer_options':[{k:v for k,v in g.items() if k!='params'} for g in opt.param_groups],'head_parent_hash':initial,'optimizer_parent_hash':oi,'rng_parent_hash':object_hash(parent_rng),
      'shared_hash':h['z_first108'],'B_hash':h['B'],'Y_hash':h['Y'],'slot108_hash':h['slot108'],'slot109_hash':h['slot109'],'full_z_hash':h['z'],'gradients':gradients,'initial_outputs_equal':True,'restoration':'pass','optimizer_updates':0}
    write_json(dest,result);restore_rng(before_rng);return result


def main():
    setup(20261202);
    if not (E4).exists(): init_e4()
    checks=source_lock();write_json(E4/'source_lock_revalidated.json',{'status':'pass','checks':checks})
    freeze_orders();tr,dev=rows();cache=E4Cache(tr,dev,load_cal());metric=metric_model();records=[]
    for seed in SEEDS:
      for label,route in A_CONDITIONS.items():records.append(validate_condition(cache,seed,label,route,metric))
    assert len({object_hash(r['schema']) for r in records})==1
    for seed in SEEDS:
        rr=[r for r in records if r['seed']==seed]
        for k in ['shared_hash','B_hash','Y_hash','head_parent_hash','optimizer_parent_hash','rng_parent_hash']:assert len({r[k] for r in rr})==1,k
    # Actual full-image prediction pipeline with GT access forbidden, then two different scoring GTs.
    gtchecks=[]
    for seed in SEEDS:
        saved,head,opt,mapping=parent_state(seed);row=dev[0];original_image=oldcore.image
        def deny_gt(r,kind):
            if kind=='gt':raise RuntimeError('GT reader forbidden during prediction')
            return original_image(r,kind)
        with patch.object(oldcore,'image',deny_gt),patch.object(priorcore,'image',deny_gt):
            outputs=input_predictions(cache,row,head,A_CONDITIONS['RS'],{'normal':A_CONDITIONS['RS'],'zero':('zero','zero')})
        yy=image(row,'gt')[0].numpy();permuted=np.roll(yy,1,axis=-1);pred=outputs['normal']['pred']
        # Complete prediction pipeline invoked again with the same cached input and no GT access.
        with patch.object(oldcore,'image',deny_gt),patch.object(priorcore,'image',deny_gt):second=input_predictions(cache,row,head,A_CONDITIONS['RS'],{'normal':A_CONDITIONS['RS']})
        assert digest(pred)==digest(second['normal']['pred'])
        l1=float(np.mean((pred.astype(np.float64)-yy)**2));l2=float(np.mean((pred.astype(np.float64)-permuted)**2));assert l1!=l2
        # Nonzero parent head, whole image versus 3-halo center.
        with torch.no_grad():
            z,b,h=cache.aligned(row,A_CONDITIONS['RS']);c=head(z);y,x=40,60;core=head(z[...,y-3:y+131,x-3:x+131])[...,3:-3,3:-3]
            err=float((core-c[...,y:y+128,x:x+128]).abs().max());assert err<=1e-6
            pre=(b+c)[0].cpu().numpy();assert np.array_equal(pre,cache.get(row)['B']+c[0].cpu().numpy())
        gtchecks.append({'seed':seed,'GT_reader_forbidden_during_all_prediction_calls':True,'same_prediction_hash':digest(pred),'GT_original_mse':l1,'GT_permuted_mse':l2,'GT_changes_loss':True,'halo_max_abs':err,'FP32_reconstruction_exact':True})
    write_json(E4/'E4_0/GT_halo_reconstruction.json',{'status':'pass','checks':gtchecks,'optimizer_updates':0})
    # Reproduce all three full 180-image parent endpoints with original locked metrics.
    for seed in SEEDS:
        saved,head,opt,mapping=parent_state(seed)
        evaluate_head(cache,seed,f'parent_{seed}',('zero','zero'),metric,head,E4/'E4_0/reproduction'/str(seed),controls=False,reproduce=True)
    report={'status':'pass','routes_checked':12,'full_parent_reproduction_outputs':540,'gradient_checks_including_zero':12,'GT_isolation_checks':3,'source_hashes_pass':True,'optimizer_name_mapping_pass':True,'frozen_hashes':cache.frozen_hashes(),'optimizer_updates':0,'supersedes':'invalidated/pre_update_implementation/E4_0/summary.json','all_prior_failures_before_optimizer_step':True}
    write_json(E4/'E4_0/summary.json',report);cache.flush()
    e4state('E4-0完整复验通过','- 旧预检回执已被完整验收替代，所有初期异常发生于optimizer.step之前、E4实际更新0。\n- 12路由的原生先验值、活动槽既定loss梯度、共同108通道/B/Y、具名optimizer状态/全部选项、parent RNG和恢复均验收通过。\n- 实际完整预测管道禁止GT读取且GT置换后预测相同；非零头halo与FP32重建通过。三个E2-L parent共540张全图输出及原锁定四指标全部复现。A与全部潜在B顺序已冻结。')
    print('E4_0_COMPLETE',json.dumps(report),flush=True)
if __name__=='__main__':main()
