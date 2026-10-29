"""Explicit-ID dataset audit; clean-pixel grouping, fail-closed split checks."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from common import sha256, write_json


def index_images(directory):
    paths = sorted(p for p in directory.rglob('*') if p.is_file() and p.suffix.lower() in ('.png', '.jpg', '.jpeg', '.bmp'))
    result = {}
    for path in paths:
        if path.stem in result:
            raise ValueError(f'Ambiguous sample ID {path.stem}: {directory}')
        result[path.stem] = path
    return result


def inspect_image(path):
    with Image.open(path) as image:
        image.load()
        if image.mode != 'RGB':
            raise ValueError(f'Expected RGB, got {image.mode}: {path}')
        pixels = np.asarray(image)
        digest = hashlib.sha256(str(pixels.shape).encode() + pixels.tobytes()).hexdigest()
        return {'sha256': sha256(path), 'pixel_sha256': digest, 'bytes': path.stat().st_size,
                'height': image.height, 'width': image.width, 'mode': image.mode}


def audit(root, source, dev_fraction=.1, seed=20261029, fixture_only=False, scene_map=None):
    if not 0 < dev_fraction < 1:
        raise ValueError('dev_fraction must be in (0,1)')
    rows = []
    scene_map = scene_map or {}
    for split in ('train', 'test'):
        directory = root / split
        if not directory.exists():
            continue
        inputs, targets = index_images(directory / 'input'), index_images(directory / 'target')
        if set(inputs) != set(targets):
            raise ValueError(f'Unpaired IDs in {split}: inputs-only={sorted(set(inputs)-set(targets))}, targets-only={sorted(set(targets)-set(inputs))}')
        for sample in sorted(inputs):
            inp, gt = inspect_image(inputs[sample]), inspect_image(targets[sample])
            if (inp['height'], inp['width']) != (gt['height'], gt['width']):
                raise ValueError(f'Shape mismatch: {split}/{sample}')
            key = split + '/' + sample
            rows.append({'sample_id': key, 'source': source, 'original_split': split,
                         'input_path': str(inputs[sample].relative_to(root)), 'gt_path': str(targets[sample].relative_to(root)),
                         'scene_id': scene_map.get(key, 'clean_pixels:' + gt['pixel_sha256']),
                         'input': inp, 'gt': gt})
    if not rows:
        raise ValueError('No pairs found')
    by_clean, by_scene = defaultdict(set), defaultdict(set)
    pixel_to_scenes = defaultdict(set)
    for row in rows:
        by_clean[row['gt']['pixel_sha256']].add(row['original_split'])
        by_scene[row['scene_id']].add(row['original_split'])
        pixel_to_scenes[row['gt']['pixel_sha256']].add(row['scene_id'])
    if any(len(splits) > 1 for splits in by_clean.values()) or any(len(splits) > 1 for splits in by_scene.values()):
        raise ValueError('Official train/test clean scene overlap detected; audit before splitting')
    if any(len(ids) > 1 for ids in pixel_to_scenes.values()):
        raise ValueError('Scene map splits identical clean pixels across identities')
    train_scenes = sorted({r['scene_id'] for r in rows if r['original_split'] == 'train'})
    if not fixture_only and len(train_scenes) < 10:
        raise ValueError('Fewer than 10 train scenes: use --fixture-only; no defensible development split')
    rng = random.Random(seed)
    rng.shuffle(train_scenes)
    n_dev = max(1, round(len(train_scenes)*dev_fraction)) if train_scenes else 0
    dev = set(train_scenes[:n_dev])
    for row in rows:
        row['project_split'] = ('engineering_fixture' if fixture_only else
                                'sealed_test' if row['original_split'] == 'test' else
                                'dev' if row['scene_id'] in dev else 'train')
    summary = {'dataset_root': str(root.resolve()), 'source': source, 'seed': seed, 'dev_fraction': dev_fraction,
               'fixture_only': fixture_only, 'pairs': len(rows), 'counts': dict(Counter(r['project_split'] for r in rows)),
               'original_counts': dict(Counter(r['original_split'] for r in rows)),
               'unique_clean_pixels': len(by_clean), 'unique_scene_ids': len(by_scene),
               'scene_identity_status': 'explicit map plus exact pixel groups' if scene_map else 'exact clean pixels only; semantic/crop audit pending',
               'duplicate_clean_groups': {key: [r['sample_id'] for r in rows if r['gt']['pixel_sha256'] == key]
                                          for key in by_clean if sum(r['gt']['pixel_sha256'] == key for r in rows) > 1},
               'warning': 'Fixture data cannot support baseline/validation claims' if fixture_only else 'Final scene leakage audit still requires source identity and similarity review'}
    return rows, summary


def contact_sheet(root, rows, output):
    """Never preview sealed test images during development."""
    eligible = [r for r in rows if r['original_split'] == 'train'][:16]
    if not eligible:
        return
    sheet = Image.new('RGB', (4*160, len(eligible)*140), 'white')
    draw = ImageDraw.Draw(sheet)
    for i, row in enumerate(eligible):
        a = np.asarray(Image.open(root/row['input_path'])).astype(np.int16)
        b = np.asarray(Image.open(root/row['gt_path'])).astype(np.int16)
        panels = [a.astype(np.uint8), b.astype(np.uint8), ((a+b)/2).astype(np.uint8), np.clip(np.abs(a-b)*4,0,255).astype(np.uint8)]
        for j, panel in enumerate(panels):
            image = Image.fromarray(panel)
            image.thumbnail((156,112))
            sheet.paste(image,(j*160,i*140+24))
            draw.text((j*160+2,i*140+3),row['sample_id']+' '+('rain','GT','overlay','abs diff x4')[j],fill='black')
    sheet.save(output)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--source',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--scene-map',type=Path,help='JSON mapping original_split/id to scene identity')
    p.add_argument('--dev-fraction',type=float,default=.1)
    p.add_argument('--seed',type=int,default=20261029)
    p.add_argument('--fixture-only',action='store_true')
    args=p.parse_args()
    rows,summary=audit(args.root,args.source,args.dev_fraction,args.seed,args.fixture_only,
                       json.loads(args.scene_map.read_text()) if args.scene_map else None)
    args.output.mkdir(parents=True,exist_ok=True)
    manifest=args.output/'pairs.jsonl'
    manifest.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    summary['manifest_sha256']=sha256(manifest)
    write_json(args.output/'audit.json',summary)
    contact_sheet(args.root,rows,args.output/'train_pair_check.png')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
