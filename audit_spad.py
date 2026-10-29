"""Audit uploaded SPA archives without assuming AST-v2 split equivalence."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from common import ROOT, sha256, write_json
from verify_dataset import inspect_image


def prefixed_index(directory, prefix):
    result = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file():
            continue
        match = re.fullmatch(re.escape(prefix) + r'-(\d+)\.png', path.name)
        if not match:
            raise ValueError(f'Unexpected image name: {path}')
        sample = int(match[1])
        if sample in result:
            raise ValueError(f'Duplicate numeric identity: {directory}/{sample}')
        result[sample] = path
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=ROOT/'manifests/spad_upload_v1')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    root = ROOT/'datasets/SPAD'
    specs = [('train_subset_6385', 'SPA-Data_6385/train/rgb_reconstruction', 6385),
             ('test_1000_candidate', 'spadata/val/rgb_reconstruction', 1000)]
    rows, errors = [], []
    for split, directory, expected in specs:
        folder = root/directory
        rains, cleans = prefixed_index(folder/'rain', 'rain'), prefixed_index(folder/'norain', 'norain')
        if len(rains) != expected or set(rains) != set(cleans):
            raise ValueError(f'Unexpected count/unpaired IDs: {split}')
        for sample in sorted(rains):
            try:
                a, b = inspect_image(rains[sample]), inspect_image(cleans[sample])
                if (a['height'], a['width']) != (b['height'], b['width']):
                    raise ValueError('Input/GT shape mismatch')
                rows.append({'sample_id': f'{split}/{sample}', 'source': 'user uploaded; see upload_2026-10-29/archive_audit.json',
                             'original_split': split,
                             'project_split': 'training_pool_unassigned' if split == 'train_subset_6385' else 'sealed_official_verification_candidate',
                             'scene_id': 'clean_pixels:'+b['pixel_sha256'],
                             'scene_identity_status': 'exact pixels only; source video/patch identity unknown',
                             'input_path': str(rains[sample].relative_to(root)), 'gt_path': str(cleans[sample].relative_to(root)),
                             'input': a, 'gt': b})
            except Exception as e:
                errors.append({'sample_id': f'{split}/{sample}', 'error': str(e)})
            if (sample+1) % 1000 == 0:
                print(split, sample+1, 'decoded', flush=True)
    groups = defaultdict(list)
    for row in rows:
        groups[row['scene_id']].append(row)
    duplicates = {key: [r['sample_id'] for r in rs] for key, rs in groups.items() if len(rs)>1}
    overlaps = {key: [r['sample_id'] for r in rs] for key, rs in groups.items() if len({r['original_split'] for r in rs})>1}
    summary = {'dataset_root': str(root), 'pairs': len(rows), 'decode_or_shape_errors': errors,
               'counts': dict(Counter(r['original_split'] for r in rows)),
               'dimensions': dict(Counter(f"{r['input']['height']}x{r['input']['width']}" for r in rows)),
               'unique_clean_pixels': len(groups), 'duplicate_clean_groups': duplicates,
               'train_test_exact_clean_overlap': overlaps,
               'official_protocol_status': 'candidate only: numeric 1000-pair file layout not proof of equivalence to AST-v2 real_test_1000.txt',
               'training_split_status': 'unassigned: 6385 is a subset, scene/video/patch grouping unknown; do not random split patches'}
    manifest = args.output/'pairs.jsonl'
    manifest.write_text(''.join(json.dumps(row, ensure_ascii=False)+'\n' for row in rows))
    summary['manifest_sha256'] = sha256(manifest)
    write_json(args.output/'audit.json', summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in ('dimensions','duplicate_clean_groups','train_test_exact_clean_overlap')}, ensure_ascii=False, indent=2))
    if errors or overlaps:
        raise RuntimeError('Audit issues recorded; do not proceed with an assumed clean split')


if __name__ == '__main__':
    main()
