"""Predeclared matched finite training; complete AdamW/RNG state at branch points."""
from rgb_correction_v1_core import *
from rgb_correction_v1_e0 import metric_model
from rgb_correction_v1_evaluate import evaluate_endpoint

def sampling(seed):
    groups={}
    for r in csv.DictReader((RUN/'sampling'/f'{seed}.csv').open()):
        groups.setdefault(int(r['step']),[]).append({'sample_id':r['sample_id'],'y':int(r['y']),'x':int(r['x'])})
    assert len(groups)==1500 and all(len(v)==8 for v in groups.values());return groups

def gradient_vector(loss,head):
    gs=torch.autograd.grad(loss,list(head.parameters()),retain_graph=True,allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if g is None else g).flatten() for p,g in zip(head.parameters(),gs)])

def snapshot(head,opt,step,seed,phase,schedule):
    return {'head':head.state_dict(),'optimizer':opt.state_dict(),'step':step,'seed':seed,'phase':phase,'rng':rng_state(),
        'sampling_sha256':sha256(RUN/'sampling'/f'{seed}.csv'),'next_batch':schedule.get(step+1),'calibration_sha256':sha256(RUN/'calibration.json'),
        'frozen_source_hashes':json.loads((RUN/'sources.json').read_text()),'source_hashes':{p.name:sha256(p) for p in Path('.').glob('rgb_correction_v1_*.py')},
        'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()}

def save_checkpoint(path,payload):
    temp=path.with_suffix('.tmp');torch.save(payload,temp);temp.replace(path)

def train_endpoint(cache,seed,phase,cal,metric):
    out=RUN/'training'/phase/str(seed);out.mkdir(parents=True,exist_ok=False);schedule=sampling(seed);head=CorrectionHead(seed).cuda();opt=optimizer(head)
    start=0;end=1000
    if phase!='E1':
        saved=torch.load(RUN/'training/E1'/str(seed)/'final.pth',map_location='cpu',weights_only=False)
        head.load_state_dict(saved['head']);opt.load_state_dict(saved['optimizer']);restore_rng(saved['rng']);start=1000;end=1500
        assert object_hash(opt.state_dict())==object_hash(saved['optimizer'])
        assert saved['next_batch']==schedule[1001]
    initial_head=module_hash(head.state_dict().items());initial_opt=object_hash(opt.state_dict());frozen=cache.frozen_hashes()
    save_checkpoint(out/'initial.pth',snapshot(head,opt,start,seed,phase,schedule))
    z,b,y,bhash=cache.batch(schedule[start+1],cal)
    with torch.no_grad():initial_output=digest(head(z))
    if phase!='E1':
        parent=CorrectionHead(seed).cuda();parent.load_state_dict(saved['head'])
        with torch.no_grad():assert initial_output==digest(parent(z))
        del parent
    write_json(out/'initialization.json',{'seed':seed,'phase':phase,'head_hash':initial_head,'optimizer_hash':initial_opt,'output_hash':initial_output,
        'frozen_hashes':frozen,'registered_parameters':sum(p.numel() for p in head.parameters()),'trainable_parameters':sum(p.numel() for p in head.parameters() if p.requires_grad),
        'prior_slot_elements_inactive':64,'start_step':start,'end_step':end,'new_updates':end-start,'sampling_sha256':sha256(RUN/'sampling'/f'{seed}.csv')})
    logs=[];audits=[];started=time.monotonic();head.train()
    for step in range(start+1,end+1):
        if step!=start+1:z,b,y,bhash=cache.batch(schedule[step],cal)
        opt.zero_grad(set_to_none=True);c=head(z)[...,3:-3,3:-3];pre=b+c;raw=(pre-y).square().mean();rgb=raw/cal['M0']
        log_per=phase=='E2_L' or step in [1,100,500,1000,1001,1100,1500]
        if log_per:
            if phase=='E2_L':per=metric(pre.clamp(0,1),y,normalize=True).mean()
            else:
                with torch.no_grad():per=metric(pre.clamp(0,1),y,normalize=True).mean()
        else:per=None
        loss=rgb+(.10*per/cal['P0'] if phase=='E2_L' else 0)
        if phase!='E1' and step-start in (1,100,500):
            # Both arms are diagnosed on their actual batch; P backward still excludes LPIPS.
            pgrad=metric(pre.clamp(0,1),y,normalize=True).mean() if phase=='E2_P' else per
            ga=gradient_vector(rgb,head);gb=gradient_vector(.10*pgrad/cal['P0'],head);na=float(ga.norm());nb=float(gb.norm())
            audits.append({'step':step,'local_step':step-start,'rgb_grad_norm':na,'weighted_LPIPS_grad_norm':nb,'cosine':float(torch.dot(ga,gb)/(ga.norm()*gb.norm())) if na and nb else None,
                'cosine_na_reason':'' if na and nb else 'zero_gradient_norm','backward_includes_LPIPS':phase=='E2_L','batch_hash':object_hash(bhash)})
        assert bool(torch.isfinite(loss)) and bool(torch.isfinite(c).all()),'nonfinite loss/output'
        loss.backward();assert not head.first.weight.grad[:,108:].any()
        layergrads={n:float(torch.sqrt(sum(p.grad.square().sum() for p in m.parameters()))) for n,m in head.named_children()}
        active=sum(int(torch.count_nonzero(p.grad)) for p in head.parameters() if p.grad is not None)
        gn=float(torch.nn.utils.clip_grad_norm_(head.parameters(),1.0));assert np.isfinite(gn)
        copies={n:p.detach().clone() for n,p in head.named_parameters()};opt.step()
        updates={n:float(torch.sqrt(sum((p-copies[k]).square().sum() for k,p in head.named_parameters() if k.startswith(n+'.')))) for n,_ in head.named_children()}
        assert all(bool(torch.isfinite(p).all()) for p in head.parameters()),'nonfinite parameters'
        assert not head.first.weight[:,108:].any()
        slot=opt.state[head.first.weight];assert not slot['exp_avg'][:,108:].any() and not slot['exp_avg_sq'][:,108:].any()
        coef=min(1.,1./(gn+1e-6));logs.append({'step':step,'local_step':step-start,'raw_mse':float(raw),'normalized_mse':float(rgb),'lpips':float(per) if per is not None else None,
            'backward_loss':float(loss),'gradient_before_clip':gn,'gradient_after_clip':gn*coef,'clip_coefficient':coef,'lr':opt.param_groups[0]['lr'],
            'out_of_range_fraction':float(((pre<0)|(pre>1)).float().mean()),'actual_nonzero_gradient_elements':active,
            **{k+'_gradient':v for k,v in layergrads.items()},**{k+'_update_norm':v for k,v in updates.items()},
            **{k+'_hash':v for k,v in bhash.items()},'batch_hash':object_hash(bhash),'zero_slot_moments':True})
        if step%100==0:
            csv_write(out/'training.csv',logs);csv_write(out/'loss_gradients.csv',audits);save_checkpoint(out/'latest.pth',snapshot(head,opt,step,seed,phase,schedule))
            print('train',phase,seed,step,'MSE',float(raw),'seconds',round(time.monotonic()-started),flush=True)
            write_json(RUN/'progress.json',{'stage':phase,'seed':seed,'step':step,'status':'training','formal_updates_completed_in_endpoint':step-start})
    save_checkpoint(out/'final.pth',snapshot(head,opt,end,seed,phase,schedule));csv_write(out/'training.csv',logs);csv_write(out/'loss_gradients.csv',audits)
    finalhash=module_hash(head.state_dict().items());assert cache.frozen_hashes()==frozen
    saved=torch.load(out/'final.pth',map_location='cpu',weights_only=False);restored=CorrectionHead(seed).cuda();restored.load_state_dict(saved['head']);ropt=optimizer(restored);ropt.load_state_dict(saved['optimizer'])
    with torch.no_grad():same=torch.equal(head(z),restored(z))
    assert same and object_hash(ropt.state_dict())==object_hash(opt.state_dict())
    checkrng=rng_state();restore_rng(saved['rng']);assert object_hash(saved['rng'])==object_hash(rng_state());restore_rng(checkrng)
    assert saved['next_batch']==schedule.get(end+1)
    write_json(out/'restoration.json',{'status':'pass','output_bitwise_equal':same,'optimizer_hash_equal':True,'rng_equal':True,'next_batch_equal':True,'optimizer_updates':0,
        'final_equals_latest_sha256':sha256(out/'final.pth')==sha256(out/'latest.pth'),'state_equal_latest':object_hash(torch.load(out/'latest.pth',map_location='cpu',weights_only=False))==object_hash(saved)})
    write_json(out/'summary.json',{'status':'complete','phase':phase,'seed':seed,'start':start,'end':end,'new_updates':end-start,'head_initial_hash':initial_head,'head_final_hash':finalhash,'frozen_initial':frozen,'frozen_final':cache.frozen_hashes(),
        'elapsed_seconds':time.monotonic()-started,'finite':True,'parameters_registered':22915,'parameters_nonzero_gradient_final':logs[-1]['actual_nonzero_gradient_elements'],'restoration':'pass'})
    del restored,ropt,opt;torch.cuda.empty_cache()
    evaluate_endpoint(cache,[cache.allowed[k] for k in sorted(cache.allowed) if cache.allowed[k]['project_split']=='dev'],head,phase+'_'+str(seed),cal,metric)
    state(phase+' seed '+str(seed)+' 完成',f'- 固定终点step{end}，本端点新增{end-start}更新；完整180图dev和1620个固定train校准窗口评价完成。\n- 骨干/先验hash未变，先验槽与对应AdamW矩始终为0；完整状态恢复检查通过，未为恢复审计追加更新。训练、梯度、四象限与FP32校正缓存见本批运行目录。')
    return head

def execute_formal(cache,train,dev,cal):
    assert json.loads((RUN/'E0/receipt.json').read_text())['status']=='pass'
    matrix=list(csv.DictReader((RUN/'run_matrix.csv').open()));metric=metric_model()
    for r in matrix:
        if r['phase']=='E1':train_endpoint(cache,int(r['seed']),'E1',cal,metric)
    from rgb_correction_v1_finalize import decide,finalize
    decision=decide('E1');state('E1 三seed统一判定',f"- 三个1000步终点全部完成后统一判断：{decision['status']}。\n- 三seed对T0/c_bar的MSE配对改善与像素非劣界逐项记录在decision.json；未按中间dev选择checkpoint。")
    if decision['status']!='pass':finalize(cache,'E1');return
    for r in matrix:
        if r['phase']=='E2':train_endpoint(cache,int(r['seed']),'E2_'+r['arm'],cal,metric)
    decide('E2');finalize(cache,'E2')
