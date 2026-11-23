"""RPSA v3 V3 key selection action audit; no adapter training."""
import argparse, csv, itertools, json, random, traceback
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from common import pad_input, write_json
from rpsa_common import load_rows
from rpsa_model import PriorPredictor, prior_maps
from rpsa_v3_common import *


def sid(row): return row['sample_id'].replace('/','_')
def select_random(shape, seed):
    w,h,q,k=shape; g=torch.Generator(device='cuda').manual_seed(seed)
    noise=torch.rand(shape, generator=g, device='cuda'); noise[...,:8]=noise[...,:8] # no-op
    noise[..., ANCHORS]=-torch.inf
    return select(noise)
def select_sets(score): return select(score)
def qkv_tokens(attn, feat):
    qkv=attn.qkv_dwconv(attn.qkv(feat))
    _,_,h,w=qkv.shape; dim=qkv.shape[1]//3; heads=attn.num_heads; c=dim//heads
    vals=[]
    for z in qkv.chunk(3,1):
        z=F.pad(z,(0,(-w)%8,0,(-h)%8),mode='reflect'); hp,wp=z.shape[-2:]
        z=z.reshape(1,heads,c,hp//8,8,wp//8,8).permute(0,3,5,1,4,6,2).reshape(-1,heads,64,c)
        vals.append(z)
    q,k,v=vals; q=F.normalize(q,dim=-1); k=F.normalize(k,dim=-1)
    return q,k,v

def scalar_windows(a):
    h,w=a.shape
    z=np.pad(a,((0,(-h)%8),(0,(-w)%8)),mode='reflect'); hp,wp=z.shape
    return torch.from_numpy(z.reshape(hp//8,8,wp//8,8).transpose(0,2,1,3).reshape(-1,64)).cuda().float()

def stat(indices, target, region):
    # indices [W,H,Q,K], target [W,64], region [H,W] positions represented as global window vector
    W,H,Q,K=indices.shape
    reg=np.asarray(region).astype(bool)
    pos=torch.from_numpy(reg).cuda()
    chosen=pos.gather(1,indices.reshape(W,H*Q*K).clamp(0,63))
    frac=float(chosen.float().mean())
    # selected target value and gradient proxy at keys
    tv=target.gather(1,indices.reshape(W,H*Q*K).clamp(0,63))
    return frac,float(tv.mean())

def overlap(a,b):
    # Convert 24 token ids to a 64-token occupancy tensor. This is exact and
    # avoids the O(W*H*Q*K*K) broadcast that made the six-rain audit impractical.
    aa=a.detach().cpu().numpy() if torch.is_tensor(a) else np.asarray(a)
    bb=b.detach().cpu().numpy() if torch.is_tensor(b) else np.asarray(b)
    shape=aa.shape[:-1]
    maf=np.zeros((int(np.prod(shape)),64),dtype=bool); mbf=np.zeros_like(maf)
    rr=np.arange(maf.shape[0])[:,None]
    maf[rr,aa.reshape(-1,aa.shape[-1])]=True; mbf[rr,bb.reshape(-1,bb.shape[-1])]=True
    ma=maf.reshape(*shape,64); mb=mbf.reshape(*shape,64)
    inter=(ma&mb).sum(-1).astype(float); union=(ma|mb).sum(-1).astype(float)
    return float((inter/24).mean()),float((inter/union.clip(1)).mean()),float((2*inter/48).mean())

def entropy(indices):
    z=np.bincount(indices.reshape(-1),minlength=64).astype(float); p=z/z.sum();p=p[p>0];return float(-(p*np.log(p)).sum()/np.log(64))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    setup(SEED); out=a.output;out.mkdir(parents=True);write_json(out/'receipt.json',receipt('V3',SEED))
    try:
      _,_,train,dev=load_rows(); cfg=config(); model,pred,feat,handle=models();
      sp=torch.load(RUN/'V2/structure_predictor.pth',map_location='cuda',weights_only=False); structure=StructurePredictor().cuda().eval();structure.load_state_dict(sp['params']);tau_s=float(sp['tau_s']); attn=model.decoder_level2[0].attn
      rows=[];pair_rows=[];oracle_rows=[]
      per_scene_maps={}
      with torch.inference_mode():
       for ii,row in enumerate(dev):
        x=image(row,'input').cuda();xp,_=pad_input(x);model(xp);f=feat['x'];rh,_=pred(f,*prior_maps(xp,cfg['thresholds']));sh=structure(f,sobel(xp));
        y=image(row,'gt').cuda();yp,_=pad_input(y);rs,_=residual_target(xp,yp,cfg['targets']); ss=(sobel(yp)/tau_s).clamp(0,1)
        # Prediction maps are permitted to use only x/f; GT only creates post-hoc oracle/region labels.
        # Selection is performed on the frozen attention feature grid.  GT maps
        # are downsampled only for post-hoc oracle scoring; they never route the
        # predicted selector.
        rmap=array(rh); smap=array(sh)
        rstar=array(F.interpolate(rs,size=f.shape[-2:],mode='area'))
        sstar=array(F.interpolate(ss,size=f.shape[-2:],mode='area'))
        q,k,v=qkv_tokens(attn,f); sim=torch.einsum('whqc,whkc->whqk',q,k)
        rp=scalar_windows(rmap); spred=scalar_windows(smap); rr=scalar_windows(rstar); sr=scalar_windows(sstar)
        # scores are key-wise maps, with same score applied to all query positions.
        scores={'S_bg_pred':sim+0.25*spred[:,None,None,:]-0.50*rp[:,None,None,:],
                'S_rain_pred':sim+0.50*rp[:,None,None,:],
                'S_bg_oracle':sim+0.25*sr[:,None,None,:]-0.50*rr[:,None,None,:],
                'S_rain_oracle':sim+0.50*rr[:,None,None,:],
                'S_sim':sim}
        sels={name:select_sets(score) for name,score in scores.items()}
        sels['S_random']=select_random(sim.shape,SEED+ii)
        # independent spatial block shuffle is generated per image and used as a predictor control.
        rsh=scalar_windows(shuffle(rmap,SEED+ii).astype(np.float32)); ssh=scalar_windows(shuffle(smap,SEED+ii+1000).astype(np.float32))
        sels['S_shuffle']=select_sets(sim+0.25*ssh[:,None,None,:]-0.50*rsh[:,None,None,:])
        rr_np, sr_np = rr.cpu().numpy(), sr.cpu().numpy()
        regions={'rain_high':(rr_np>=np.quantile(rr_np,.8)),'structure_high':(sr_np>=np.quantile(sr_np,.8))}
        # Target values in every selection; scene-independent per image records.
        rec={'sample_id':row['sample_id'],'scene_id':row['scene_id']}
        for name,ind in sels.items():
            rec[name+'_entropy']=entropy(ind.cpu().numpy()); rec[name+'_anchor_rate']=float((ind[...,:4].unsqueeze(-1)==torch.tensor(ANCHORS,device='cuda')).any(-1).float().mean())
            for region,mask in regions.items():
                frac,val=stat(ind,rr if region=='rain_high' else sr,mask)
                rec[f'{name}_{region}_frac']=frac;rec[f'{name}_{region}_value']=val
        for pred_name,oracle_name in [('S_bg_pred','S_bg_oracle'),('S_rain_pred','S_rain_oracle')]:
            ov,j,d=overlap(sels[pred_name],sels[oracle_name]); rec[pred_name+'_oracle_overlap']=ov;rec[pred_name+'_oracle_jaccard']=j;rec[pred_name+'_oracle_dice']=d
        rows.append(rec)
        # Selection indices are audit records; keep them on CPU so 180 images
        # cannot accumulate feature-sized CUDA allocations.
        # Token ids are in [0, 63]; uint8 keeps the complete set audit while
        # avoiding multi-gigabyte int64 retention across 180 images.
        per_scene_maps.setdefault(row['scene_id'],[]).append({name: ind.cpu().to(torch.uint8) for name, ind in sels.items()})
        if (ii+1)%30==0: print(f'V3 {ii+1}/180',flush=True)
      handle.remove()
      # cross-rain set overlap for predicted branches, scene-level paired values.
      for scene,arr in per_scene_maps.items():
       for i,j in itertools.combinations(range(len(arr)),2):
        for name in ('S_bg_pred','S_rain_pred','S_shuffle'):
         ov,jc,dc=overlap(arr[i][name],arr[j][name]);pair_rows.append({'scene_id':scene,'pair_i':i,'pair_j':j,'selector':name,'overlap':ov,'jaccard':jc,'dice':dc})
      scenes=group(rows); pairs=group(pair_rows,('scene_id','selector'))
      # Metrics are paired at scene level; random expectation is 0.2 for target fractions and 4/24 anchors.
      def mean(key, sel): return float(np.mean([z[key] for z in scenes if z.get('selector',sel)==sel]))
      def vals(key,sel): return [z[key] for z in scenes if z['selector']==sel]
      # convert wide rows to long selector rows for clean aggregation
      long=[]
      for z in rows:
       for name in ('S_bg_pred','S_rain_pred','S_bg_oracle','S_rain_oracle','S_sim','S_random','S_shuffle'):
        long.append({'sample_id':z['sample_id'],'scene_id':z['scene_id'],'selector':name,**{k[len(name)+1:]:v for k,v in z.items() if k.startswith(name+'_')}})
      lscene=group(long,('scene_id','selector'))
      selectors={s:[z for z in lscene if z['selector']==s] for s in ('S_bg_pred','S_rain_pred','S_bg_oracle','S_rain_oracle','S_sim','S_random','S_shuffle')}
      checks={'rain_high_gain_over_random':np.mean([z['rain_high_frac'] for z in selectors['S_rain_pred']])-np.mean([z['rain_high_frac'] for z in selectors['S_random']])>=.05,
              'structure_gain_over_random':np.mean([z['structure_high_frac'] for z in selectors['S_bg_pred']])-np.mean([z['structure_high_frac'] for z in selectors['S_random']])>=.05,
              'rain_direction_24_scenes':sum(a['rain_high_frac']>b['rain_high_frac'] for a,b in zip(selectors['S_rain_pred'],selectors['S_random']))>=24,
              'bg_direction_24_scenes':sum(a['structure_high_frac']>b['structure_high_frac'] for a,b in zip(selectors['S_bg_pred'],selectors['S_random']))>=24,
              'pred_vs_shuffle_rain':np.mean([z['rain_high_frac'] for z in selectors['S_rain_pred']])>np.mean([z['rain_high_frac'] for z in selectors['S_shuffle']]),
              'pred_vs_shuffle_bg':np.mean([z['structure_high_frac'] for z in selectors['S_bg_pred']])>np.mean([z['structure_high_frac'] for z in selectors['S_shuffle']])}
      csv_write(out/'per_image_wide.csv',rows);csv_write(out/'per_image_long.csv',long);csv_write(out/'per_scene.csv',lscene);csv_write(out/'cross_rain_per_scene.csv',pairs)
      checks={k:bool(v) for k,v in checks.items()}
      summary={'stage':'V3','judgment':'pass' if all(checks.values()) else 'fail','checks':checks,'means':{s:{k:boot([z[k] for z in selectors[s]]) for k in ('rain_high_frac','structure_high_frac','rain_high_value','structure_high_value','oracle_overlap','oracle_jaccard') if k in selectors[s][0]} for s in selectors},'cross_rain':{s:{k:boot([z[k] for z in pairs if z['selector']==s]) for k in ('overlap','jaccard','dice')} for s in ('S_bg_pred','S_rain_pred','S_shuffle')},'scene_count':30,'images':180,'selectors':['S_bg_pred','S_rain_pred','S_bg_oracle','S_rain_oracle','S_sim','S_random','S_shuffle'],'sealed_test_used':False,'oracle_deployable':False}
      write_json(out/'summary.json',summary);print(json.dumps(summary,ensure_ascii=False),flush=True)
    except BaseException:
      write_json(out/'failure.json',{'traceback':traceback.format_exc(),'sealed_test_used':False});raise
if __name__=='__main__':main()
