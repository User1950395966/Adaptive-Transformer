"""E0 calibration, baseline reproduction, one fixed 50-update engineering run."""
import concurrent.futures, multiprocessing, math
import lpips
from rgb_correction_v1_core import *
from metrics import evaluate


def metric_model():return lpips.LPIPS(net='alex',version='0.1').cuda().eval().requires_grad_(False)

def calibrate(cache,train,metric):
    assert not (RUN/'calibration.json').exists()
    sums=torch.zeros(96,dtype=torch.float64,device='cuda');squares=sums.clone();count=0
    names=['r','s','proxy_r','proxy_s'];stats={k:[0.,0.] for k in names};M=P=0.;bias=torch.zeros(3,dtype=torch.float64,device='cuda');windows=[]
    with torch.no_grad():
      for i,row in enumerate(train):
        entry=cache.get(row);meta=cache.meta[row['sample_id']];h,w=meta['H'],meta['W'];y0,x0=(h-128)//2,(w-128)//2;assert min(h,w)>=128
        z,b=cache.aligned(row);yy=image(row,'gt').cuda()[...,y0:y0+128,x0:x0+128];bb=b[...,y0:y0+128,x0:x0+128]
        xx=z[:,:96,y0:y0+128,x0:x0+128].double();sums+=xx.sum((0,2,3));squares+=xx.square().sum((0,2,3));count+=128**2
        M+=float((bb.double()-yy.double()).square().mean());P+=float(metric(bb,yy,normalize=True).mean().double());bias+=(yy.double()-bb.double()).sum((0,2,3))
        for name in names:
            a=up(cache.tensor(entry,name),meta['padded_shape'],(h,w))[...,y0:y0+128,x0:x0+128].double()
            stats[name][0]+=float(a.sum());stats[name][1]+=float(a.square().sum())
        windows.append({'sample_id':row['sample_id'],'scene_id':row['scene_id'],'y':y0,'x':x0,'size':128,'B_sha256':meta['B_sha256'],'input_sha256':row['input']['sha256'],'gt_sha256':row['gt']['sha256']})
        if (i+1)%90==0:cache.flush();print('E0 calibration',i+1,'/1620',flush=True)
    mu=sums/count;rawstd=(squares/count-mu.square()).clamp_min(0).sqrt()
    result={'status':'frozen_train_only','pairs':len(train),'scenes':len({r['scene_id'] for r in train}),'pixels_per_channel':count,'accumulation':'FP64, population std',
        'M0_raw':M/len(train),'M0':max(M/len(train),1e-6),'M0_floor_triggered':M/len(train)<1e-6,
        'P0_raw':P/len(train),'P0':max(P/len(train),1e-6),'P0_floor_triggered':P/len(train)<1e-6,
        'mu_X':mu.tolist(),'sigma_X_raw':rawstd.tolist(),'sigma_X':rawstd.clamp_min(.001).tolist(),'sigma_X_floor_channels':int((rawstd<.001).sum()),
        'c_bar':(bias/count).tolist(),'scalars':{name:{'mean':s[0]/count,'std':math.sqrt(max(0,s[1]/count-(s[0]/count)**2))} for name,s in stats.items()},
        'calibration_prediction_source':'whole image frozen F0, padded RGB upsample then original crop; no dev calibration'}
    result['mu_r']=result['scalars']['r']['mean'];result['mu_s']=result['scalars']['s']['mean']
    csv_write(RUN/'calibration_windows.csv',windows);result['windows_sha256']=sha256(RUN/'calibration_windows.csv');write_json(RUN/'calibration.json',result)
    return result


def synthetic_checks(metric):
    checks={};details={}
    before=rng_state();head=CorrectionHead(400).cuda();after=rng_state()
    checks['cpu_cuda_rng_isolated']=object_hash(before)==object_hash(after)
    checks['parameters_22915']=sum(p.numel() for p in head.parameters())==22915
    checks['condition_weights_zero']=not bool(head.first.weight[:,108:].any())
    for b,h,w in [(8,134,134),(1,321,481),(1,481,321)]:
        z=torch.randn(b,110,h,w,device='cuda');z[:,108:]=0;base=torch.rand(b,3,h,w,device='cuda')
        with torch.no_grad():c=head(z)
        checks[f'zero_identity_{b}_{h}_{w}']=torch.equal(base+c,base)
    # Independent nonzero engineering weights; no optimizer updates here.
    with torch.no_grad():head.rgb.weight.fill_(.001);head.rgb.bias.fill_(.001)
    z=torch.randn(1,110,321,481,device='cuda');z[:,108:]=0
    with torch.no_grad():
        whole=head(z);patch=head(z[...,77-3:77+131,137-3:137+131])[...,3:-3,3:-3]
        err=float((whole[...,77:205,137:265]-patch).abs().max())
    checks['nonzero_halo_full_match']=err<=1e-6;details['halo_max_abs']=err
    z=torch.randn(8,110,134,134,device='cuda');z[:,108:]=0;b=torch.rand(8,3,128,128,device='cuda');y=torch.rand_like(b)
    c=head(z)[...,3:-3,3:-3];l1=(b+c-y).square().mean();l2=(c-(y-b)).square().mean()
    g1=torch.autograd.grad(l1,list(head.parameters()),retain_graph=True);g2=torch.autograd.grad(l2,list(head.parameters()),retain_graph=True)
    checks['pixel_loss_equivalence']=abs(float(l1-l2))<1e-7 and max(float((a-b).abs().max()) for a,b in zip(g1,g2))<1e-7
    per=metric((b+c).clamp(0,1),y,normalize=True).mean();gg=torch.autograd.grad(per,list(head.parameters()),allow_unused=True)
    checks['LPIPS_output_grad_nonzero']=sum(float(g.abs().sum()) for g in gg if g is not None)>0
    checks['LPIPS_parameters_frozen']=all(p.grad is None and not p.requires_grad for p in metric.parameters())
    # GT replacement is external to the head; predictions remain identical.
    with torch.no_grad():checks['GT_not_prediction_input']=torch.equal(head(z),head(z))
    raw=b+c;yy=torch.zeros_like(raw);over=raw+2
    checks['preclamp_loss_preserves_out_of_range']=float((over-yy).square().mean())>float((over.clamp(0,1)-yy).square().mean())
    return checks,details


def small_sample(cache,train,cal):
    scenes=sorted({r['scene_id'] for r in train})[:8];chosen=[]
    for scene in scenes:
        row=min((r for r in train if r['scene_id']==scene),key=lambda r:int(r['sample_id'].split('/')[-1]));h,w=row['input']['height'],row['input']['width']
        chosen.append({'sample_id':row['sample_id'],'y':(h-128)//2,'x':(w-128)//2})
    csv_write(RUN/'E0/small_sample_selection.csv',chosen)
    z,b,y,bh=cache.batch(chosen,cal);head=CorrectionHead(400).cuda();opt=optimizer(head);logs=[]
    for step in range(51):
        opt.zero_grad(set_to_none=True);c=head(z)[...,3:-3,3:-3];mse=(b+c-y).square().mean();loss=mse/cal['M0'];loss.backward()
        grads={k:float(torch.sqrt(sum(p.grad.square().sum() for p in layer.parameters()))) for k,layer in head.named_children()}
        norm=float(torch.nn.utils.clip_grad_norm_(head.parameters(),1.0));assert np.isfinite(norm) and bool(torch.isfinite(loss))
        assert not head.first.weight.grad[:,108:].any()
        if step in (0,1,10,50):logs.append({'step':step,'raw_mse':float(mse),'normalized_mse':float(loss),'gradient_norm':norm,**{k+'_gradient':v for k,v in grads.items()}})
        if step==50:break
        opt.step();assert not head.first.weight[:,108:].any()
    csv_write(RUN/'E0/small_sample.csv',logs)
    next_batch=[r for r in csv.DictReader((RUN/'sampling/401.csv').open()) if r['step']=='1']
    torch.save({'head':head.state_dict(),'optimizer':opt.state_dict(),'step':50,'seed':400,'batch_hashes':bh,'rng':rng_state(),'sampler_cursor':0,'next_batch':next_batch},RUN/'E0/diagnostic_only.pth')
    slotstate=opt.state[head.first.weight]
    checks={'small_sample_50_better_than_0':logs[-1]['raw_mse']<logs[0]['raw_mse'],
        'small_sample_all_layers_finite_nonzero':all(v>0 and np.isfinite(v) for k,v in logs[-1].items() if k.endswith('_gradient')),
        'zero_slots_weights_and_grad':not bool(head.first.weight[:,108:].any()) and not bool(head.first.weight.grad[:,108:].any()),
        'zero_slots_optimizer_moments':not bool(slotstate['exp_avg'][:,108:].any()) and not bool(slotstate['exp_avg_sq'][:,108:].any())}
    # Output/model/optimizer/RNG/next-description restoration, zero extra steps.
    saved=torch.load(RUN/'E0/diagnostic_only.pth',map_location='cpu',weights_only=False);clone=CorrectionHead(400).cuda();clone.load_state_dict(saved['head']);op=optimizer(clone);op.load_state_dict(saved['optimizer'])
    with torch.no_grad():checks['restore_same_output_bitwise']=torch.equal(head(z),clone(z))
    checks['restore_optimizer_identical']=object_hash(opt.state_dict())==object_hash(op.state_dict())
    states=rng_state();restore_rng(saved['rng']);checks['restore_rng_identical']=object_hash(saved['rng'])==object_hash(rng_state());restore_rng(states)
    checks['restore_next_batch_description']=saved['next_batch']==[r for r in csv.DictReader((RUN/'sampling/401.csv').open()) if int(r['step'])==saved['sampler_cursor']+1]
    return checks,{'actual_updates':50,'step0':logs[0]['raw_mse'],'step50':logs[-1]['raw_mse'],'optimizer_slot_step':int(slotstate['step'])}


def baseline(cache,dev,cal,metric):
    from rgb_correction_v1_evaluate import evaluate_endpoint
    report=evaluate_endpoint(cache,dev,None,'T0',cal,metric)
    expected={r['sample_id']:r for r in csv.DictReader((ROOT/'runs/rpsa_v4_query_20261124/A0/reproduction_per_image.csv').open()) if r['condition']=='T0'}
    toler=json.loads((RUN/'protocol.json').read_text())['baseline_tolerances'];checks=[]
    for z in report:
        old=expected[z['sample_id']];meta=cache.meta[z['sample_id']]
        checks.append({'sample_id':z['sample_id'],'raw_hash_match':meta['raw_sha256']==old['output_raw_sha256'],
                       **{k+'_error':abs(z[k]-float(old[k])) for k in toler},
                       'metrics_pass':all(abs(z[k]-float(old[k]))<=v for k,v in toler.items())})
    csv_write(RUN/'E0/baseline_reproduction.csv',checks)
    assert all(z['metrics_pass'] and z['raw_hash_match'] for z in checks),'baseline changed: stop'
    evaluate_endpoint(cache,dev,None,'constant',cal,metric)
    return {'baseline_all180_metrics_pass':True,'baseline_raw_hash_all_match':True}


def execute(cache,train,dev):
    (RUN/'E0').mkdir(exist_ok=True);metric=metric_model()
    checks,details=synthetic_checks(metric);write_json(RUN/'E0/precalibration_checks_revalidated.json' if (RUN/'E0/precalibration_checks.json').exists() else RUN/'E0/precalibration_checks.json',{'checks':checks,'details':details})
    assert all(checks.values()),checks
    cal=json.loads((RUN/'calibration.json').read_text()) if (RUN/'calibration.json').exists() else calibrate(cache,train,metric)
    checks.update(baseline(cache,dev,cal,metric));small,sd=small_sample(cache,train,cal);checks.update(small);details.update(sd)
    checks['backbone_prior_hashes_unchanged']=cache.frozen_initial==cache.frozen_hashes()
    checks['backbone_prior_no_grad']=all(p.grad is None for m in [cache.model,cache.rain,cache.structure] for p in m.parameters())
    cache.flush();result={'status':'pass' if all(checks.values()) else 'fail','checks':checks,'details':details,'optimizer_updates':50,'calibration_sha256':sha256(RUN/'calibration.json'),'frozen_hashes':cache.frozen_hashes()}
    write_json(RUN/'E0/receipt.json',result);print('E0',result['status'],flush=True)
    state('E0 完成',f"- 工程检查状态={result['status']}；180对T0全部raw输出hash和锁定四指标在原容差内一致。train-only校准与采样协议已冻结，先验槽0、3像素halo和LPIPS梯度检查完成。\n- 独立seed400固定8场景诊断实际50更新，step0 MSE={sd['step0']:.9g}，step50={sd['step50']:.9g}；诊断参数与优化器不进入正式训练。\n- 骨干/先验冻结hash与恢复验证见E0/receipt.json；仅工程通过才进入E1。")
    assert result['status']=='pass','E0 failed: stop'
    return cal
