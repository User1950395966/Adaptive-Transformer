"""CSV-based E6 endpoint and extension rules."""
from rgb_correction_v1_e5_decide import compare, pixel_pass, read_json, record


def extension(history, decision, spec):
    if decision['eligible']:
        return 'eligible_at_15000', {}
    if not all(v['quality']['joint_pass'] for t in spec['extension_rule']['quality_points_required']
               for v in history[t]['endpoints'].values()):
        return 'insufficient_quality_interval_evidence', {}
    threshold = spec['extension_rule']['at_least_two_seeds_latest_three_interval_lpips_abs_change_ge']
    evidence = {}
    for label, runs in decision['candidates'].items():
        shifts = {}
        for seed in runs:
            values = [history[t]['endpoints'][f'{label}/{seed}']['comparison']['lpips']['mu']
                      for t in (13500,14000,14500,15000)]
            shifts[seed] = [abs(b/a-1) for a,b in zip(values,values[1:])]
        evidence[label] = dict(active=all(v['active_signal'] for v in runs.values()), changes=shifts,
                               moving_seeds=[s for s,v in shifts.items() if max(v)>=threshold])
    if any(v['active'] and len(v['moving_seeds'])>=2 for v in evidence.values()):
        return 'extend_all', evidence
    if all(len(v['moving_seeds'])<2 for v in evidence.values()):
        return 'no_eligible_after_plateau', evidence
    return 'no_eligible_after_sufficient_training_signal', evidence


def terminal(root, e5, step, observation, e5_spec, e6_spec, routes, seeds):
    contrasts, candidates = [], {c:{} for c in routes if c!='0'}
    for seed in seeds:
        def table(c):
            return root/f'evaluation/E6/{c}/{seed}/{step}/whole_per_image.csv'
        def original(c):
            return e5/f'evaluation/E5_B/{c}/{seed}/10500/whole_per_image.csv'
        for name in e5_spec['B_gain']['five_contrasts']:
            c,ctrl = name.split('-')
            stats = compare(table(c),table(ctrl),e5_spec)
            gain = -stats['lpips']['point']
            initial = -compare(original(c),original(ctrl),e5_spec)['lpips']['point']
            row = dict(seed=seed,contrast=name,stats=stats,gain_pct=100*gain,gain_10500_pct=100*initial,
                       delta_gain_percentage_points=100*(gain-initial))
            contrasts.append(row)
            if ctrl!='0':
                continue
            ep = observation['endpoints'][f'{c}/{seed}']
            control = observation['endpoints'][f'0/{seed}']
            usage = read_json(table(c).parent/'summary.json')['usage']
            assert set(usage)==set(c.lower())
            saved = read_json(root/f'E6/{c}/{seed}/restoration_{step}.json')
            log = saved['last_batch']
            active = all(log[f'{key}_{stat}']>0 for key,slot in zip(('rain','structure'),routes[c]) if slot!='zero'
                         for stat in ('grad_l2','exp_avg_sq_l2','delta_l2'))
            learned = active and all(v['pass'] for v in usage.values()) and saved['status']=='pass'
            gate = e6_spec['prior_gain']
            practical = stats['lpips']['mu'] <= (1-gate['minimum_each_seed'])*stats['lpips']['ref_mu']
            q99 = stats['lpips']['q99'] < gate['lpips_q99_less_than']
            pixel = pixel_pass(stats,e5_spec)
            candidates[c][str(seed)] = dict(**row, active_signal=active, learned_and_used=learned, usage=usage,
                quality=ep['quality'], practical_pass=practical,q99_pass=q99,pixel_pass=pixel,
                eligible=bool(practical and q99 and pixel and learned and ep['quality']['joint_pass'] and control['quality']['joint_pass']))
    return dict(step=step,contrasts=contrasts,candidates=candidates,
                eligible=[c for c,v in candidates.items() if all(r['eligible'] for r in v.values())])
