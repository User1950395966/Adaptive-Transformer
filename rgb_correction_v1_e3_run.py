"""E3-A fixed 0/R/S/RS matrix driver; A decision is made only after all 12 endpoints."""
from rgb_correction_v1_e3_core import *
from rgb_correction_v1_e3_train import train_one
from rgb_correction_v1_e0 import metric_model

def main():
    setup(20261129);assert json.loads((E3/'E3_0/summary.json').read_text())['status']=='pass'
    tr,dv=rows();cache=E3Cache(tr,dv,load_cal());metric=metric_model()
    order=[(s,c) for c in ['0','R','S','RS'] for s in SEEDS];random.Random(20261129).shuffle(order)
    write_json(E3/'E3_A/run_order.json',{'seed':20261129,'order':[{'seed':s,'condition':c} for s,c in order],'predeclared':True})
    for seed,label in order:
        train_one(cache,seed,label,A_CONDITIONS[label],metric)
        write_json(E3/'progress.json',{'stage':'E3_A','seed':seed,'condition':label,'completed_endpoints':len(list((E3/'E3_A').glob('*/*/summary.json'))),'formal_updates':len(list((E3/'E3_A').glob('*/*/summary.json')))*500,'status':'training_or_evaluation_complete'})
    e3state('E3-A 12端点完成','- 0/R/S/RS四条件×401/402/403均完成step2000，所有端点使用同seed E2-L step1500 parent、匹配step1501–2000批次。\n- 先验条件、共享输入、训练状态、槽梯度/权重/Adam矩、180图FP32评价与四象限记录已保存；尚未依据结果执行E3-B。')
    print('E3_A_COMPLETE',flush=True)
if __name__=='__main__':main()
