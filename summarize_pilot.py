"""Archive pilot statistics and standalone figures without selecting a method."""
import csv
import json
from pathlib import Path
import statistics
import os

from common import ROOT, write_json

os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'cache/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    run=ROOT/'runs/m4_cpu_pilot_v1'
    rows=list(csv.DictReader((run/'interventions.csv').open()))
    stats=json.loads((run/'attention_statistics.json').read_text())
    samples=sorted({r['sample_id'] for r in rows})
    table=[]
    for sample in samples:
        selected=[r for r in rows if r['sample_id']==sample]
        controls={}
        for prefix in ('random_','amplitude_matched_random_'):
            values=[float(r['delta_mse']) for r in selected if r['strategy'].startswith(prefix)]
            controls[prefix.rstrip('_')]={'n':len(values),'min':min(values),'max':max(values),'mean':statistics.mean(values)}
        htop=next(float(r['delta_mse']) for r in selected if r['strategy']=='h_top')
        table.append({'sample_id':sample,'h_top_delta_mse':htop,'controls':controls,
                      'h_top_in_random_range':controls['random']['min']<=htop<=controls['random']['max'],
                      'h_top_in_amplitude_control_range':controls['amplitude_matched_random']['min']<=htop<=controls['amplitude_matched_random']['max']})
    write_json(run/'pilot_summary.json',{'samples':table,
               'intervention_seconds_total':sum(float(r['cpu_seconds']) for r in rows),
               'decision':'No consistent evidence for h superiority; keep negative findings. Do not select layers, budgets or train a reliability module from two scenes.',
               'next':'Controlled Rain200L checkpoint and larger independent dev scenes on available GPU; then early/mid/late layers and oracle reliability.',
               'limits':['2 scenes, 1 layer, 1 head, deletion fraction 0.25 only',
                         'SPAD-pretrained transfer; Rain200L-trained baseline not yet available',
                         '5 random masks per control are mask repetitions, not independent scenes',
                         'Amplitude matching uses only three coarse strata; no exact matching claim',
                         'No single-channel Spearman or GT reliability oracle completed']})
    fig,axes=plt.subplots(1,2,figsize=(10,3.6),constrained_layout=True)
    colors=plt.get_cmap('tab10')
    labels=['h_top','h_bottom','u_top','u_bottom','a_top','a_bottom','random','amp-matched']
    for index,sample in enumerate(samples):
        rs=[r for r in rows if r['sample_id']==sample]
        for j,label in enumerate(labels):
            values=[float(r['delta_mse'])*1e5 for r in rs if r['strategy']==label or
                    (label=='random' and r['strategy'].startswith('random_')) or
                    (label=='amp-matched' and r['strategy'].startswith('amplitude_matched_random_'))]
            offset=np.linspace(-.12,.12,len(values))
            axes[index].scatter(np.full(len(values),j)+offset,values,s=26,color=colors(j),alpha=.85)
        axes[index].axhline(0,color='gray',linewidth=.8)
        axes[index].set_xticks(range(len(labels)),labels,rotation=45,ha='right')
        axes[index].set_ylabel('Change in RGB MSE (x 1e-5)')
        axes[index].set_title(f'{sample}, delete 6 of 24 keys, head 0')
        axes[index].grid(axis='y',alpha=.2)
    fig.suptitle('CPU pilot: positive change means deletion harms reconstruction',fontsize=11)
    fig.savefig(run/'deletion_effects.pdf');fig.savefig(run/'deletion_effects.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,3.4),constrained_layout=True)
    for ax,record in zip(axes,stats):
        c=record['channels'];x=np.arange(c+1)/c
        for key in ('h','u','a'):
            values=np.sort(np.asarray(record[key]))[::-1]
            y=np.r_[0,np.cumsum(values)/values.sum()]
            ax.plot(x,y,label=key)
        ax.plot([0,1],[0,1],linestyle='--',color='gray',label='uniform')
        ax.set_title(record['sample_id']);ax.set_xlabel('Fraction of key channels')
        ax.set_ylabel('Cumulative normalized score');ax.legend();ax.grid(alpha=.2)
    fig.suptitle('Each score normalized separately; u/a are not attention probabilities',fontsize=10)
    fig.savefig(run/'concentration.pdf');fig.savefig(run/'concentration.png',dpi=180);plt.close(fig)
    print('Archived pilot summary, concentration and deletion plots:',run)


if __name__=='__main__':
    main()
