"""Complete V3 raw window/head, set, pair and scene audit with no optimizer updates."""
import csv,gzip,itertools,json,math,traceback
import numpy as np
import torch
import torch.nn.functional as F
from common import pad_input,write_json
from rpsa_v3_adapter import RPSAv3,windows,shuffle8
from rpsa_v3_common import *
from rpsa_v3_select import overlap

DEST=RUN/'V3_raw'
NAMES=['bg_pred','rain_pred','bg_oracle','rain_oracle','sim','random','bg_shuffle','rain_shuffle']


def stats(indices,r,s,mask_r,mask_s,oracle):
    # all maps [1,N,1,64,1]; outputs [windows,heads] after averaging all queries.
    def values(a):
        a=a.squeeze(-1).unsqueeze(-2).expand(1,-1,4,64,64)
        return a.gather(-1,indices).mean((-1,-2))[0]
    hitr=values(mask_r);hits=values(mask_s)
    mr=values(r);ms=values(s)
    occ=torch.zeros(*indices.shape[:-1],64,device=indices.device).scatter_(-1,indices,1)
    freq=occ.mean(-2)/24
    entropy=-(freq*freq.clamp_min(1e-20).log()).sum(-1)/math.log(64)
    cmp=torch.zeros_like(occ).scatter_(-1,oracle,1)
    inter=(occ*cmp).sum(-1)
    unique=occ.sum(-1)
    return {'rain_high_frac':hitr.cpu().numpy(),'structure_high_frac':hits.cpu().numpy(),
            'r_star_mean':mr.cpu().numpy(),'s_star_mean':ms.cpu().numpy(),
            'gradient_mass_coverage':(ms*24/(s.sum((-1,-2)).squeeze(-1)[0,:,None].clamp_min(1e-10))).cpu().numpy(),
            'oracle_overlap':(inter/24).mean(-1)[0].cpu().numpy(),
            'oracle_jaccard':(inter/(48-inter)).mean(-1)[0].cpu().numpy(),
            'oracle_dice':(inter/24).mean(-1)[0].cpu().numpy(),
            'entropy':entropy[0].cpu().numpy(),
            'k_min':unique.amin(-1)[0].cpu().numpy(),'k_max':unique.amax(-1)[0].cpu().numpy(),
            'duplicates':(1-unique/24).mean(-1)[0].cpu().numpy(),
            'corner_rate':occ[...,ANCHORS].mean((-1,-2))[0].cpu().numpy()}


def main():
    setup();DEST.mkdir(exist_ok=False);write_json(DEST/'receipt.json',receipt('V3_raw'))
    try:
        assert json.loads((RUN/'V2/summary.json').read_text())['judgment']=='pass'
        _,_,_,dev=load_rows();model=RPSAv3().cuda().eval();feat={}
        hook=model.adapter.register_forward_pre_hook(lambda m,i:feat.update(x=i[0].detach()))
        images=[];pairs=[];stored={};(DEST/'sets').mkdir()
        with gzip.open(DEST/'per_window_head.csv.gz','wt') as file:
            writer=None
            with torch.inference_mode():
                for i,row in enumerate(dev):
                    xp,_=pad_input(image(row,'input').cuda());model(xp);x=feat['x'];h,w=x.shape[-2:]
                    q,k,v=[windows(a) for a in model.adapter.base.qkv_dwconv(model.adapter.base.qkv(x)).chunk(3,1)]
                    sim=F.normalize(q,dim=-1)@F.normalize(k,dim=-1).transpose(-1,-2)
                    rh,sh=model.adapter.outputs['r_hat'],model.adapter.outputs['s_hat']
                    rp,sp=[windows(z,1).squeeze(-1).unsqueeze(-2) for z in [rh,sh]]
                    yp,_=pad_input(image(row,'gt').cuda())
                    rr,_=residual_target(xp,yp,config()['targets']);ss=(sobel(yp)/model.tau_s).clamp(0,1)
                    rr=F.interpolate(rr,size=(h,w),mode='area');ss=F.interpolate(ss,size=(h,w),mode='area')
                    mr=torch.from_numpy(topmask(array(rr)).astype(np.float32)).to(rr.device)[None,None]
                    ms=torch.from_numpy(topmask(array(ss)).astype(np.float32)).to(ss.device)[None,None]
                    r,s,mr,ms=[windows(z,1) for z in [rr,ss,mr,ms]]
                    ro,so=[z.squeeze(-1).unsqueeze(-2) for z in [r,s]]
                    rsh,ssh=[windows(z,1).squeeze(-1).unsqueeze(-2) for z in [shuffle8(rh),shuffle8(sh,SEED+1000)]]
                    g=torch.Generator(device='cuda').manual_seed(SEED+i)
                    sets={'bg_pred':select(sim+.25*sp-.5*rp),'rain_pred':select(sim+.5*rp),
                          'bg_oracle':select(sim+.25*so-.5*ro),'rain_oracle':select(sim+.5*ro),
                          'sim':select(sim),'random':select(torch.rand(sim.shape,device='cuda',generator=g)),
                          'bg_shuffle':select(sim+.25*ssh-.5*rsh),'rain_shuffle':select(sim+.5*rsh)}
                    for name,inds in sets.items():
                        oracle=sets['bg_oracle'] if name.startswith('bg') else sets['rain_oracle']
                        st=stats(inds,r,s,mr,ms,oracle)
                        key={'sample_id':row['sample_id'],'scene_id':row['scene_id'],'selector':name}
                        images.append({**key,**{k:float(a.mean()) for k,a in st.items()}})
                        nh,nw=(h+7)//8,(w+7)//8
                        for wind in range(nh*nw):
                            for head in range(4):
                                line={**key,'window':wind,'window_y':wind//nw,'window_x':wind%nw,'head':head,**{k:float(a[wind,head]) for k,a in st.items()}}
                                if writer is None:writer=csv.DictWriter(file,fieldnames=list(line));writer.writeheader()
                                writer.writerow(line)
                    key=row['sample_id'].replace('/','_')
                    cpu={n:inds.cpu().numpy().astype(np.uint8) for n,inds in sets.items()}
                    np.savez_compressed(DEST/'sets'/f'{key}.npz',**cpu)
                    stored.setdefault(row['scene_id'],[]).append((row['sample_id'],cpu))
                    if (i+1)%30==0:print('V3_raw',i+1,flush=True)
        hook.remove()
        for scene,arr in stored.items():
            for a,b in itertools.combinations(arr,2):
                for name in NAMES:
                    o,j,d=overlap(a[1][name][0],b[1][name][0])
                    pairs.append({'scene_id':scene,'pair_a':a[0],'pair_b':b[0],'selector':name,'overlap':o,'jaccard':j,'dice':d})
        scenes=group(images,('scene_id','selector'));ps=group(pairs,('scene_id','selector'))
        by={name:{s['scene_id']:s for s in scenes if s['selector']==name} for name in NAMES}
        contrasts=[]
        for scene in sorted(by['bg_pred']):
            z={'scene_id':scene}
            for br,metric in [('rain','rain_high_frac'),('bg','structure_high_frac')]:
                for control in ['random','sim',br+'_shuffle']:
                    z[br+'_minus_'+control]=by[br+'_pred'][scene][metric]-by[control][scene][metric]
            z['rain_minus_bg_r']=by['rain_pred'][scene]['r_star_mean']-by['bg_pred'][scene]['r_star_mean']
            z['bg_minus_rain_s']=by['bg_pred'][scene]['s_star_mean']-by['rain_pred'][scene]['s_star_mean']
            contrasts.append(z)
        ci=summarize(contrasts)
        checks={'rain_gain_005':ci['rain_minus_random']['mean']>=.05,'bg_gain_005':ci['bg_minus_random']['mean']>=.05,
                'directions_24':sum(z['rain_minus_bg_r']>0 and z['bg_minus_rain_s']>0 for z in contrasts)>=24,
                'rain_stable_vs_random_shuffle':ci['rain_minus_random']['lo95']>0 and ci['rain_minus_rain_shuffle']['lo95']>0,
                'bg_stable_vs_random_shuffle':ci['bg_minus_random']['lo95']>0 and ci['bg_minus_bg_shuffle']['lo95']>0,
                'k24_all':all(z['k_min']==24 and z['k_max']==24 for z in images),
                'anchors_complete_no_duplicates':all(z['corner_rate']==1 and z['duplicates']==0 for z in images)}
        csv_write(DEST/'per_image.csv',images);csv_write(DEST/'per_scene.csv',scenes)
        csv_write(DEST/'per_pair.csv',pairs);csv_write(DEST/'cross_rain_per_scene.csv',ps);csv_write(DEST/'scene_contrasts.csv',contrasts)
        report={'judgment':'pass' if all(checks.values()) else 'fail','checks':checks,'contrast_bootstrap':ci,
                'bootstrap':summarize(scenes,('selector',)),'cross_rain_bootstrap':summarize(ps,('selector',)),
                'raw_query_sets':'sets/*.npz uint8 indices; no query removed','sealed_test_used':False,'optimizer_updates':0}
        write_json(DEST/'summary.json',report);print(json.dumps({'judgment':report['judgment'],'checks':checks,'contrasts':ci}),flush=True)
    except BaseException:
        write_json(DEST/'failure.json',{'traceback':traceback.format_exc(),'sealed_test_used':False});raise
if __name__=='__main__':main()
