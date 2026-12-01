"""Zero-update replay of fixed controls against final same-budget A-0, with hash checks."""
from rgb_correction_v1_e3_core import *
from rgb_correction_v1_e3_eval import routes

def main():
    setup(20261129);tr,dev=rows();cache=E3Cache(tr,dev,load_cal());total=0;maxsse=0.
    for label in ['R','S','RS']:
      for seed in SEEDS:
        out=E3/'evaluation'/label/str(seed);state=torch.load(E3/'E3_A'/label/str(seed)/'final.pth',map_location='cpu',weights_only=False);head=CorrectionHead(seed).cuda();head.load_state_dict(state['head']);head.eval()
        defs=routes(label,A_CONDITIONS[label]);expected={};expected_q={}
        for mode in defs:
            path=out if mode=='normal' else out/'controls'/mode
            expected[mode]={r['sample_id']:r for r in csv.DictReader((path/'whole_per_image.csv').open())}
            expected_q[mode]={(r['sample_id'],r['quadrant']):r for r in csv.DictReader((path/'quadrants_per_image.csv').open())}
        allrows=[];hashrows=[]
        for row in dev:
            sid=row['sample_id'];key=sid.replace('/','_');entry=cache.get(row);meta=cache.meta[sid];outputs={}
            with torch.no_grad():
                base_z,b,h=cache.aligned(row,('zero','zero'))
                for mode,condition in defs.items():
                    # Same aligned shared input, independent exact full-image slot transform.
                    slots=condition_slots(entry,meta,cache.cal,condition);z=torch.cat([base_z[:,:108],slots],1);c=head(z);pred=(b+c).clamp(0,1)
                    cc=c[0].cpu().numpy();pp=pred[0].cpu().numpy();ref=expected[mode][sid]
                    assert digest(cc)==ref['c_sha256'] and digest(pp)==ref['output_sha256'],(label,seed,sid,mode)
                    outputs[mode]=pp
                    hashrows.append({'sample_id':sid,'scene_id':row['scene_id'],'mode':mode,'original_c_hash_match':True,'original_output_hash_match':True})
            # Input-only all-mode replay complete before GT read.
            y=image(row,'gt')[0].numpy();bb=entry['B'];parent=np.clip(bb+np.load(OLD/'evaluation'/f'E2_L_{seed}'/'maps'/f'{key}.npz')['c'],0,1)
            zero=np.clip(bb+np.load(E3/'evaluation/0'/str(seed)/'maps'/f'{key}.npz')['c'],0,1)
            ids=np.load(ROOT/'runs/rpsa_v4_query_20261124/A0/region_cache'/f'{key}.npz')['full_quadrant_ids'];masks={q:ids==i for i,q in enumerate(QUADS)}
            for mode,p in outputs.items():
                for reference,baseline in [('T0',bb),('parent',parent),('0',zero)]:
                    rr=region_stats(p,y,baseline,masks,{'sample_id':sid,'scene_id':row['scene_id'],'mode':mode,'reference':reference});allrows.extend(rr)
                    if reference=='T0':
                        for r in rr:
                            err=abs(r['sse']-float(expected_q[mode][(sid,r['quadrant'])]['sse']));maxsse=max(maxsse,err);assert err<1e-10
                total+=1
        csv_write(out/'all_controls_all_references_per_image.csv',allrows);csv_write(out/'control_replay_hash_checks.csv',hashrows)
        scene=[]
        for mode in defs:
            for reference in ['T0','parent','0']:
                for z in summarize_scenes([r for r in allrows if r['mode']==mode and r['reference']==reference],True):scene.append({**z,'mode':mode,'reference':reference})
        csv_write(out/'all_controls_all_references_per_scene.csv',scene)
        print('control region replay',label,seed,'matched',len(hashrows),'outputs',flush=True)
    write_json(E3/'control_region_replay_audit.json',{'status':'pass','same_fixed_control_outputs_replayed':total,'original_c_and_prediction_hashes_match':True,'max_original_region_SSE_difference':maxsse,'references':['T0','parent_E2_L','same_budget_A_0'],'all_predictions_before_GT':True,'optimizer_updates':0,'new_conditions':0})
if __name__=='__main__':main()
