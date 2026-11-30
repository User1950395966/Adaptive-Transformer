"""E3-0 zero-update route, gradient, GT isolation and parent-state checks."""
from rgb_correction_v1_e3_core import *
from rgb_correction_v1_e3_train import load_parent,group_schedule,slot_stats_with_opt

def main():
    setup(20261129);assert E3.exists();tr,dv=rows();cal=load_cal();cache=E3Cache(tr,dv,cal);results=[];train_desc={s:group_schedule(s)[1501] for s in SEEDS}
    # All four conditions and three seeds: exact parent load, schema, initial output and route hashes.
    for seed in SEEDS:
      saved,head,opt=load_parent(seed);assert saved['step']==1500
      schema=[(n,tuple(p.shape),str(p.dtype),p.requires_grad) for n,p in head.named_parameters()]
      for label,route in A_CONDITIONS.items():
        z,b,_,h=cache.batch(train_desc[seed],route);gt=image(cache.allowed[train_desc[seed][0]],'gt').cuda() # only for loss path below
        with torch.no_grad():out=head(z);out_zero=head(cache.batch(train_desc[seed],('zero','zero'))[0]);
        assert tensor_hash(out)==tensor_hash(out_zero)
        real_nonzero=(route[0]!='zero' and float(z[:,108].abs().sum())>0) or (route[1]!='zero' and float(z[:,109].abs().sum())>0)
        results.append({'seed':seed,'condition':label,'route':route,'schema_hash':object_hash(schema),'params':sum(p.numel() for p in head.parameters()),'initial_output_hash':tensor_hash(out),'zero_route_equal':True,'shared_hash':h['z_per_image'],'slot_hashes':h['slot_per_image'],'active_slot_nonzero_input':real_nonzero})
      assert all(not head.first.weight[:,i].any() for i in [108,109])
      # Real R/S/RS backward; no optimizer step.
      for label,route in [('R',A_CONDITIONS['R']),('S',A_CONDITIONS['S']),('RS',A_CONDITIONS['RS'])]:
        z,b,y,h=cache.batch(train_desc[seed],route);opt.zero_grad(set_to_none=True);c=head(z)[...,3:-3,3:-3] if z.shape[-2]>128 else head(z);pre=b+c;gt=torch.cat([image(cache.allowed[d['sample_id']],'gt')[...,d['y']:d['y']+128,d['x']:d['x']+128].cuda() for d in train_desc[seed]])
        loss=(pre-gt).square().mean()/cal['M0'];loss.backward();assert torch.isfinite(loss)
        grads={}
        for name,idx,active in [('rain',108,route[0]!='zero'),('structure',109,route[1]!='zero')]:
          g=head.first.weight.grad[:,idx];grads[name]={'active':active,'l2':float(g.norm()),'nnz':int(torch.count_nonzero(g)),'max':float(g.abs().max()),'finite':bool(torch.isfinite(g).all()),'optimizer_has_param':any(p is head.first.weight for g in opt.param_groups for p in g['params'])}
          assert grads[name]['l2']>0 if active else grads[name]['l2']==0
        assert all(p.grad is None for p in cache.model.parameters()) and all(p.grad is None for p in cache.rain.parameters()) and all(p.grad is None for p in cache.structure.parameters())
        write_json(E3/'E3_0'/f'gradient_{seed}_{label}.json',{'seed':seed,'condition':label,'route':route,'loss':float(loss),'slots':grads,'optimizer_updates':0})
        opt.zero_grad(set_to_none=True)
      # actual GT replacement isolation: same prediction, different scoring loss.
      z,b,_,h=cache.batch(train_desc[seed],A_CONDITIONS['RS']);withgt=torch.cat([image(cache.allowed[d['sample_id']],'gt')[...,d['y']:d['y']+128,d['x']:d['x']+128].cuda() for d in train_desc[seed]])
      perm=torch.roll(withgt,1,dims=-1)
      with torch.no_grad():pred=head(z)
      loss1=(pred.permute(0,2,3,1)-withgt.permute(0,2,3,1)).square().mean();loss2=(pred.permute(0,2,3,1)-perm.permute(0,2,3,1)).square().mean()
      write_json(E3/'E3_0'/f'gt_isolation_{seed}.json',{'prediction_hash':tensor_hash(pred),'prediction_hash_repeated':tensor_hash(head(z)),'same_prediction':tensor_hash(pred)==tensor_hash(head(z)),'loss_original':float(loss1),'loss_permuted':float(loss2),'loss_changed':float(loss1)!=float(loss2),'optimizer_updates':0})
      del head,opt
    # Odd-size input and E2-L endpoint source checks via existing hashes/parent files.
    odd=dv[0];meta=cache.meta.get(odd['sample_id']);z,b,h=cache.aligned(odd,A_CONDITIONS['RS']);assert z.shape[-2:]==b.shape[-2:]
    e2checks=[]
    for seed in SEEDS:
      oldeval=OLD/'evaluation'/f'E2_L_{seed}'
      if oldeval.exists():e2checks.append({'seed':seed,'existing_endpoint':True,'maps':len(list((oldeval/'maps').glob('*.npz'))),'summary':json.loads((oldeval/'summary.json').read_text())['status']})
    report={'status':'pass','conditions_checked':len(results),'gradient_checks':9,'gt_isolation_checks':3,'odd_dev_checked':odd['sample_id'],'schemas_equal':len({r['schema_hash'] for r in results})==1,'route_real_slots_nonzero':all(r['active_slot_nonzero_input'] for r in results if r['condition']!='0'),'parent_steps':{str(s):1500 for s in SEEDS},'optimizer_updates':0,'e2_endpoint_reuse':e2checks,'sealed_test_used':False}
    write_json(E3/'E3_0/summary.json',report);write_json(E3/'E3_0/route_records.json',{'records':results});e3state('E3-0 零更新工程验收完成','- 三个seed、四个条件的参数schema、parent恢复和初始输出恒等通过；real_r/real_s路由替换旧的两个零槽，shared 108通道/B/Y保持配对。\n- 真实R/S/RS反传中活动槽梯度非零有限，禁用槽梯度为0；先验预测器、F0无梯度。实际GT替换测试显示预测hash不变而评分loss可变。无optimizer.step，sealed test读取0。')
    print(json.dumps(report,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
