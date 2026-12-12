import json, hashlib
from .stats import build
from .data import RUN

def qualify(c, comp):
    def get(ref): return comp[f'100:{c}-' + ref]
    m0=get('M0'); m2=get('M2'); m3=get('M3')
    def gate(x, pct, psnr=-.05):
        return x['lpips_gain_pct']['point']>=pct and x['lpips_diff']['q975']<0 and x['psnr_diff']['point']>=psnr and x['ssim_diff']['point']>=-.0005 and x['mse_rel']['point']<=.01
    return {'M0':gate(m0,1),'M2':gate(m2,.25),'M3':(m3['lpips_diff']['point']<0 and m3['psnr_diff']['point']>=-.03 and m3['ssim_diff']['point']>=-.0005 and m3['mse_rel']['point']<=.01),'all':gate(m0,1) and gate(m2,.25) and (m3['lpips_diff']['point']<0 and m3['psnr_diff']['point']>=-.03 and m3['ssim_diff']['point']>=-.0005 and m3['mse_rel']['point']<=.01)}
def main():
    data=build(); c=data['comparisons']; candidates=['M3_keyOnly','M3_noCC','M3_noCond','M3_noKey']; rows=[]
    for k in candidates:
        q=qualify(k,c); rows.append({'candidate':k,'qualifies':q,'mean_lpips_vs_M3':c[f'100:{k}-M3']['lpips_diff']['point']})
    elig=[r for r in rows if r['qualifies']['all']]
    selected=min(elig,key=lambda r:r['mean_lpips_vs_M3'])['candidate'] if elig else None
    out={'candidates':rows,'selected':selected,'status':'candidate_selected' if selected else 'retain_M3_no_qualifier'}
    out['sha256']=hashlib.sha256(json.dumps(out,sort_keys=True).encode()).hexdigest()
    json.dump(out,open(RUN/'selection.json','w'),indent=2)
    print(json.dumps(out,indent=2))
if __name__=='__main__': main()
