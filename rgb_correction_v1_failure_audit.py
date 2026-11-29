"""Read-only forensic audit of the E0 mask stop; performs zero optimizer updates."""
from rgb_correction_v1_core import *
from rpsa_v4_common import gt_maps
from metrics import evaluate
import lpips

def main():
    setup(20261129);rows=[json.loads(t) for t in (ROOT/'manifests/rain200l_v1/pairs.jsonl').read_text().splitlines()]
    row=next(r for r in rows if r['sample_id']=='train/1006');x=image(row,'input').cuda();y=image(row,'gt').cuda();xp,_=pad_input(x);shape=(xp.shape[-2]//2,xp.shape[-1]//2)
    thresholds=json.loads(REGIONS.read_text())['thresholds'];oldfolder=ROOT/'runs/rpsa_v4_query_20261124/A0';index=next(r for r in json.loads((oldfolder/'region_cache/index.json').read_text())['images'] if r['sample_id']==row['sample_id'])
    old=np.load(oldfolder/'region_cache/train_1006.npz')['full_quadrant_ids'];conditions={};masks={};structures={}
    with torch.no_grad():
        for name,inp in [('original_image_layout',x),('contiguous_cached_layout',x.contiguous())]:
            maps=gt_maps(inp,y,shape,thresholds);ids=np.full(old.shape,255,np.uint8)
            for j,q in enumerate(QUADS):ids[maps['full'][q][0,0].cpu().numpy()]=j
            masks[name]=ids
            conditions[name]={'input_stride':list(inp.stride()),'input_sha256':digest(inp),'mask_sha256':digest(ids),'source_mask_sha256':index['full_mask_sha256'],
                'different_pixels':int((ids!=old).sum()),'counts':{q:int((ids==j).sum()) for j,q in enumerate(QUADS)},'input_file_sha256_matches':row['input']['sha256']==index['input_sha256'],'GT_file_sha256_matches':row['gt']['sha256']==index['gt_sha256']}
        # Loss of original layout also affects shape/stride of residual map through r* arithmetic.
        from rpsa_v3_common import residual_target,config
        r1,_=residual_target(x,y,config()['targets']);r2,_=residual_target(x.contiguous(),y,config()['targets'])
        rdiff=(r1-r2).abs();s1=sobel(y);s2=sobel(y.contiguous())
    np.savez_compressed(RUN/'E0/mask_forensic_maps.npz',old=old,original=masks['original_image_layout'],cached=masks['contiguous_cached_layout'])
    differing=masks['original_image_layout']!=masks['contiguous_cached_layout'];rr1=r1[0,0].cpu().numpy();rr2=r2[0,0].cpu().numpy()
    changed=[]
    for yy,xx in np.argwhere(differing)[:100]:changed.append({'y':int(yy),'x':int(xx),'r_original':float(rr1[yy,xx]),'r_cached':float(rr2[yy,xx]),'t_R':thresholds['t_R'],'old_id':int(old[yy,xx]),'new_id':int(masks['contiguous_cached_layout'][yy,xx])})
    csv_write(RUN/'E0/mask_changed_pixels_first100.csv',changed)
    b=np.load(RUN/'evaluation/T0/maps/train_1006.npz')['B'];raw=np.load(oldfolder/'cache/T0_train_1006.npz')['raw'];h,w=old.shape;oldb=np.clip(raw[:,:h,:w],0,1)
    metric=lpips.LPIPS(net='alex',version='0.1').cuda().eval().requires_grad_(False)
    with torch.no_grad():lp=float(metric(torch.from_numpy(b)[None].cuda(),y,normalize=True))
    rgb=evaluate(b.transpose(1,2,0),y[0].cpu().numpy().transpose(1,2,0),'project_rgb_float')
    expected=next(z for z in csv.DictReader((oldfolder/'reproduction_per_image.csv').open()) if z['condition']=='T0' and z['sample_id']==row['sample_id'])
    tol=json.loads((RUN/'protocol.json').read_text())['baseline_tolerances'];allmetrics={**rgb,'lpips':lp}
    report={'status':'root_cause_identified_not_resumed','sample_id':row['sample_id'],'conditions':conditions,
        'input_values_identical':conditions['original_image_layout']['input_sha256']==conditions['contiguous_cached_layout']['input_sha256'],
        'r_star_max_abs_difference':float(rdiff.max()),'r_star_changed_values':int((rdiff!=0).sum()),'GT_sobel_layout_max_abs_difference':float((s1-s2).abs().max()),
        'cached_B_matches_old_bitwise':bool(np.array_equal(b,oldb)),
        'single_image_baseline_scores':allmetrics,'single_image_baseline_errors':{k:abs(allmetrics[k]-float(expected[k])) for k in tol},
        'single_image_baseline_all_within_tolerance':all(abs(allmetrics[k]-float(expected[k]))<=tol[k] for k in tol),
        'scope':'one-image forensic check only; not E0 180-image baseline acceptance','optimizer_updates':0,'formal_training_started':False,'E0_small_sample_started':False,
        'resume_decision':'stopped under E0 hard stop; no E0 rerun, no E1/E2','proposed_fix':'reuse byte-verified frozen original full-resolution masks, independently validate native input/GT/source and threshold SHA; preserve original layout if regenerating, including r* reduction numerical order'}
    write_json(RUN/'E0/failure_root_cause.json',report);print(json.dumps(report,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
