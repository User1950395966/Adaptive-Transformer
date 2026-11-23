"""Final V4 T2 key overlap and paired directional audit, no training."""
import json,traceback
import numpy as np
import torch
import torch.nn.functional as F
from common import pad_input,write_json
from rpsa_v3_common import *
from rpsa_v3_adapter import RPSAv3,windows
from rpsa_v3_components import VALID
from rpsa_v3_select import overlap


def main():
    setup();out=VALID/'final_keys';out.mkdir(exist_ok=False);write_json(out/'receipt.json',receipt('V4_final_keys'))
    try:
        _,_,_,dev=load_rows();model=RPSAv3().cuda().eval().requires_grad_(False)
        model.load_state_dict(torch.load(VALID/'T2/final.pth',map_location='cpu',weights_only=False)['state'])
        model.adapter.collect=True;per=[]
        with torch.inference_mode():
            for i,row in enumerate(dev):
                xp,_=pad_input(image(row,'input').cuda())
                model.adapter.mode='normal';model(xp)
                pred={br:model.adapter.stats[br+'_indices'].long().cuda() for br in ['bg','rain']}
                h,w=model.adapter.outputs['r_hat'].shape[-2:]
                model.adapter.mode='shuffle';model(xp)
                shuffled={br:model.adapter.stats[br+'_indices'].long().cuda() for br in ['bg','rain']}
                yp,_=pad_input(image(row,'gt').cuda());r,_=residual_target(xp,yp,config()['targets']);s=(sobel(yp)/model.tau_s).clamp(0,1)
                model.adapter.mode='oracle';model.adapter.oracle=(r,s);model(xp)
                oracle={br:model.adapter.stats[br+'_indices'].long().cuda() for br in ['bg','rain']}
                model.adapter.mode='normal';model.adapter.oracle=None
                rf=F.interpolate(r,size=(h,w),mode='area');sf=F.interpolate(s,size=(h,w),mode='area')
                masks=[torch.from_numpy(topmask(array(a)).astype(np.float32)).cuda()[None,None] for a in [rf,sf]]
                tensors=[windows(a,1).squeeze(-1).unsqueeze(-2).expand(1,-1,4,64,64) for a in masks]
                gen=torch.Generator(device='cuda').manual_seed(SEED+i)
                rand=select(torch.rand(tensors[0].shape,device='cuda',generator=gen))
                both_overlap=overlap(pred['bg'][0],pred['rain'][0])[0]
                for br in ['bg','rain']:
                    o,j,d=overlap(pred[br][0],oracle[br][0])
                    record={'sample_id':row['sample_id'],'scene_id':row['scene_id'],'branch':br,'oracle_overlap':o,'oracle_jaccard':j,'oracle_dice':d,'bg_rain_overlap':both_overlap}
                    for name,inds in [('pred',pred[br]),('shuffle',shuffled[br]),('random',rand)]:
                        for target,tensor in zip(['rain_high','structure_high'],tensors):
                            record[name+'_'+target]=float(tensor.gather(-1,inds).mean())
                    per.append(record)
                if (i+1)%30==0:print('V4 final key',i+1,flush=True)
        scenes=group(per,('scene_id','branch'));cs=[]
        for z in scenes:
            metric='rain_high' if z['branch']=='rain' else 'structure_high'
            cs.append({'scene_id':z['scene_id'],'branch':z['branch'],
                       'pred_minus_random':z['pred_'+metric]-z['random_'+metric],
                       'pred_minus_shuffle':z['pred_'+metric]-z['shuffle_'+metric]})
        ci=summarize(cs,('branch',));checks={br+'_increment_persists':ci[br]['pred_minus_random']['lo95']>0 and ci[br]['pred_minus_shuffle']['lo95']>0 for br in ['bg','rain']}
        csv_write(out/'per_image.csv',per);csv_write(out/'per_scene.csv',scenes);csv_write(out/'contrasts.csv',cs)
        write_json(out/'summary.json',{'checks':checks,'contrast_bootstrap':ci,'bootstrap':summarize(scenes,('branch',)),'optimizer_updates':0,'sealed_test_used':False})
        print(json.dumps({'checks':checks,'contrasts':ci}),flush=True)
    except BaseException:
        write_json(out/'failure.json',{'traceback':traceback.format_exc(),'sealed_test_used':False});raise
if __name__=='__main__':main()
