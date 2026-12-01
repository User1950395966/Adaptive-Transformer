"""Execute the fixed matrix and conditional branch; resumable only at complete endpoints."""
import traceback
from rgb_correction_v1_e3_core import *
from rgb_correction_v1_e3_train import train_one
from rgb_correction_v1_e0 import metric_model

def main():
    setup(20261129);assert json.loads((E3/'E3_0/summary.json').read_text())['status']=='pass'
    a,b=freeze_orders();tr,dv=rows();cache=E3Cache(tr,dv,load_cal());metric=metric_model()
    for r in a:
        train_one(cache,r['seed'],r['condition'],r['route'],metric)
    from rgb_correction_v1_e3_decide import decide_A,decide_B,finalize
    choice=decide_A()
    if choice:
        active=[r for r in b if (r['condition'].startswith(choice+'_') if choice!='RS' else r['condition'].startswith('RS_'))]
        from rgb_correction_v1_e3_zero import validate_condition
        for r in active:validate_condition(cache,r['seed'],r['condition'],r['route'],metric,'E3_B/preflight')
        for r in active:train_one(cache,r['seed'],r['condition'],r['route'],metric,'E3_B')
        decide_B(choice)
    finalize(cache)
if __name__=='__main__':
    try:main()
    except BaseException:
        write_json(E3/('failure_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'.json'),{'traceback':traceback.format_exc(),'automatic_numerical_retrain':False})
        raise
