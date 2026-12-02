"""Matched E4 continuation with per-step actual slot-learning audits."""
from rgb_correction_v1_e4_core import *

def slot_values(head,opt):
    weight=head.first.weight;state=opt.state[weight];out={}
    for name,i in [('rain',108),('structure',109)]:
        w=weight.detach()[:,i];g=weight.grad[:,i] if weight.grad is not None else torch.zeros_like(w)
        out[name]={'weight_l2':float(w.norm()),'weight_nnz':int(w.count_nonzero()),'grad_l2':float(g.norm()),'grad_nnz':int(g.count_nonzero()),'grad_max':float(g.abs().max()),
            'exp_avg_l2':float(state['exp_avg'][:,i].norm()),'exp_avg_sq_l2':float(state['exp_avg_sq'][:,i].norm()),'optimizer_step':int(state['step'])}
    return out

def snapshot_slots(head,opt,step,z):
    weight=head.first.weight;state=opt.state[weight];out={'step':step,'slots':{},'projection_RMS':{}}
    for name,i in [('rain',108),('structure',109)]:
        out['slots'][name]={'weight':weight.detach()[:,i].flatten().cpu().tolist(),'gradient':weight.grad[:,i].flatten().cpu().tolist() if weight.grad is not None else [0.]*32,
            'exp_avg':state['exp_avg'][:,i].flatten().cpu().tolist(),'exp_avg_sq':state['exp_avg_sq'][:,i].flatten().cpu().tolist(),'optimizer_step':int(state['step'])}
    with torch.no_grad():
        for name,lo,hi in [('X',0,96),('RGB',96,105),('cues',105,108),('rain',108,109),('structure',109,110)]:
            p=F.conv2d(z[:,lo:hi],weight[:,lo:hi]);out['projection_RMS'][name]=float(p.square().mean().sqrt())
    return out

def checkpoint(path,head,opt,seed,label,stage,step,sch,logs):
    val={'head':head.state_dict(),'optimizer':opt.state_dict(),'rng':rng_state(),'step':step,'seed':seed,'condition':label,'stage':stage,'next_batch':sch.get(step+1),'logs':logs,
         'parent_sha256':hfile(PARENT[seed]),'sampling_sha256':hfile(E4/'sampling'/f'{seed}_2000.csv'),'source_hashes':{p.name:hfile(p) for p in Path('.').glob('rgb_correction_v1_e4_*.py')}}
    tmp=path.with_suffix('.tmp');torch.save(val,tmp);tmp.replace(path)

def train_one(cache,seed,label,condition,metric,stage='E4_A',start_step=2000,end_step=5000,observe=None,eval_cache=None,parent_override=None):
    out=E4/stage/label/str(seed);out.mkdir(parents=True,exist_ok=False)
    saved,head,opt,mapping=parent_state(seed,parent_override);sch=schedule(seed);cal=cache.cal
    write_json(out/'optimizer_mapping.json',{'mapping':mapping,'all_options':[{k:v for k,v in g.items() if k!='params'} for g in opt.param_groups]})
    assert end_step>start_step and int(saved["step"])==start_step
    checkpoint(out/'initial.pth',head,opt,seed,label,stage,start_step,sch,[])
    z,b,y,h=cache.batch(sch[start_step+1],condition)
    assert object_hash(rng_state())==object_hash(saved['rng']),'cache miss consumed RNG'
    with torch.no_grad():initial_output=digest(head(z));probe=z.detach().clone()
    write_json(out/'initialization.json',{'head_hash':object_hash(head.state_dict()),'optimizer_hash':object_hash(opt.state_dict()),'rng_hash':object_hash(rng_state()),'initial_output_hash':initial_output,
        'common_hash':h['z_first108'],'B_hash':h['B'],'Y_hash':h['Y'],'slot108_hash':h['slot108'],'slot109_hash':h['slot109'],'full_z_hash':h['z'],'parent_sha256':hfile(PARENT[seed]),'parameters_registered':22915,'parameters_trainable':22915})
    write_json(out/f'slot_snapshot_{start_step}.json',snapshot_slots(head,opt,start_step,z))
    logs=[];zero_streak={'rain':0,'structure':0};started=time.monotonic();head.train()
    for step in range(start_step+1,end_step+1):
        if step>start_step+1:z,b,y,h=cache.batch(sch[step],condition)
        before={n:p.detach().clone() for n,p in head.named_parameters()};opt.zero_grad(set_to_none=True)
        c=head(z)[...,3:-3,3:-3];pre=b+c;raw=(pre-y).square().mean();per=metric(pre.clamp(0,1),y,normalize=True).mean();loss=raw/cal['M0']+.10*per/cal['P0']
        assert torch.isfinite(loss) and torch.isfinite(c).all();loss.backward()
        grads={n:float(torch.sqrt(sum(p.grad.square().sum() for p in m.parameters()))) for n,m in head.named_children()}
        before_slots=slot_values(head,opt)
        for j,(name,idx) in enumerate([('rain',108),('structure',109)]):
            g=head.first.weight.grad[:,idx];assert torch.isfinite(g).all()
            if condition[j]=='zero':assert not g.any()
            elif step==start_step+1:assert float(g.norm())>0,'condition_not_learning: first gradient'
        active=sum(int(p.grad.count_nonzero()) for p in head.parameters() if p.grad is not None)
        gn=float(torch.nn.utils.clip_grad_norm_(head.parameters(),1.0));assert np.isfinite(gn);opt.step()
        slots=slot_values(head,opt)
        for j,(name,idx) in enumerate([('rain',108),('structure',109)]):
            delta=float((head.first.weight[:,idx]-before['first.weight'][:,idx]).norm());slots[name]['delta_l2']=delta
            if condition[j]=='zero':assert all(slots[name][k]==0 for k in ['weight_l2','grad_l2','delta_l2','exp_avg_l2','exp_avg_sq_l2'])
            else:
                zero_streak[name]=zero_streak[name]+1 if delta==0 else 0
                if step==1501:assert delta>0 and slots[name]['weight_l2']>0 and slots[name]['exp_avg_sq_l2']>0,'condition_not_learning: first update'
                assert zero_streak[name]<10,'condition_not_learning: ten consecutive unchanged steps'
        assert all(torch.isfinite(p).all() for p in head.parameters())
        updates={n:float(torch.sqrt(sum((p-before[k]).square().sum() for k,p in head.named_parameters() if k.startswith(n+'.')))) for n,_ in head.named_children()}
        coef=min(1.,1./(gn+1e-6))
        logs.append({'step':step,'raw_mse':float(raw),'normalized_mse':float(raw/cal['M0']),'lpips':float(per),'loss':float(loss),'gradient_before_clip':gn,'gradient_after_clip':gn*coef,'clip_coefficient':coef,'lr':opt.param_groups[0]['lr'],
            'active_grad_elements':active,'out_of_range_fraction':float(((pre<0)|(pre>1)).float().mean()),'z_first108_hash':h['z_first108'],'B_hash':h['B'],'Y_hash':h['Y'],'descriptors_hash':h['descriptors'],
            'slot108_hash':h['slot108'],'slot109_hash':h['slot109'],'full_z_hash':h['z'],'rain_input_rms':float(z[:,108].square().mean().sqrt()),'structure_input_rms':float(z[:,109].square().mean().sqrt()),
            **{f'{n}_{k}':v for n,s in slots.items() for k,v in s.items()},**{n+'_gradient':v for n,v in grads.items()},**{n+'_update_norm':v for n,v in updates.items()}})
        if step in [start_step+1,start_step+10,start_step+100,end_step] or (observe and step in observe):
            snap=snapshot_slots(head,opt,step,z);snap['raw_gradient_before_clipping']=before_slots
            write_json(out/f'slot_snapshot_{step}.json',snap)
        if step in [start_step+100,end_step]:
            diffs={}
            with torch.no_grad():
                normal=head(probe)
                for j,(name,idx) in enumerate([('rain',108),('structure',109)]):
                    drop=probe.clone();drop[:,idx]=0;diffs[name]=float((head(drop)-normal).square().mean().sqrt())
            write_json(out/f'probe_dependency_{step}.json',{'probe':'seed first formal batch','c_RMS_differences':diffs,'optimizer_updates':0})
        if step%100==0 or step==start_step+1 or (observe and step in observe):
            csv_write(out/'training.csv',logs);checkpoint(out/'latest.pth',head,opt,seed,label,stage,step,sch,logs)
            write_json(E4/'progress.json',{'stage':stage,'condition':label,'seed':seed,'step':step,'status':'training','updates_this_endpoint':step-start_step})
            print('E4 train',stage,label,seed,step,'MSE',float(raw),'seconds',round(time.monotonic()-started),flush=True)
        if observe and step in observe:
            checkpoint(out/f'checkpoint_{step}.pth',head,opt,seed,label,stage,step,sch,logs)
            if eval_cache is not None:
                from rgb_correction_v1_e4_eval import evaluate_checkpoint
                evaluate_checkpoint(eval_cache,seed,label,condition,metric,out/f'checkpoint_{step}.pth',E4/'evaluation'/'E4_A'/label/str(seed)/str(step))
    checkpoint(out/'final.pth',head,opt,seed,label,stage,end_step,sch,logs)
    fs=torch.load(out/'final.pth',map_location='cpu',weights_only=False);clone=CorrectionHead(seed).cuda();clone.load_state_dict(fs['head']);co=optimizer(clone);co.load_state_dict(fs['optimizer'])
    assert object_hash(co.state_dict())==object_hash(opt.state_dict())
    with torch.no_grad():assert torch.equal(clone(probe),head(probe))
    restore_rng(fs['rng']);assert object_hash(rng_state())==object_hash(fs['rng'])
    assert fs['next_batch']==sch.get(end_step+1)
    write_json(out/'restoration.json',{'status':'pass','output_bitwise':True,'optimizer_equal':True,'rng_equal':True,'next_batch_equal':True,'optimizer_updates':0})
    write_json(out/'summary.json',{'status':'complete','stage':stage,'seed':seed,'condition':label,'route':condition,'updates':end_step-start_step,'start_step':start_step,'end_step':end_step,'parent_sha256':hfile(PARENT[seed]),'slot_final':slot_values(head,opt),
        'first_learning_pass':True,'ten_step_no_change_failure':False,'frozen_hashes':cache.frozen_hashes(),'initial_head_hash':object_hash(saved['head']),'final_head_hash':object_hash(head.state_dict()),'registered_parameters':22915,'trainable_parameters':22915,'actual_nonzero_gradient_elements':active})
    assert cache.frozen_hashes()==cache.frozen_initial
    del head,opt,clone,co;torch.cuda.empty_cache();cache.flush()
    e4state(f'{stage} {label} seed{seed}完成',f'- 从step{start_step}续训到step{end_step}，更新{end_step-start_step}次；checkpoint、状态恢复、采样和槽审计已保存。\n- 骨干与先验保持冻结，共同输入与条件槽分开记录hash。')
