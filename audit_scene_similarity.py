"""Deterministic near-duplicate screening, not proof of semantic independence."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.fft import dctn

from common import sha256, write_json


def signature(image):
    gray = np.asarray(image.convert('L').resize((32,32), Image.Resampling.LANCZOS), dtype=np.float64)
    low = dctn(gray, norm='ortho')[:8,:8].flatten()[1:]
    return sum(int(v) << i for i,v in enumerate(low > np.median(low)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args=p.parse_args()
    rows=[json.loads(line) for line in args.manifest.read_text().splitlines()]
    unique={r['gt']['pixel_sha256']:r for r in rows}
    records=[]
    for key,row in sorted(unique.items()):
        with Image.open(args.root/row['gt_path']) as im:
            # pHash screening considers rotations and reflection to find trivial augmentations.
            variants=[im.transpose(mode) for mode in (Image.Transpose.ROTATE_90,Image.Transpose.ROTATE_180,
                                                       Image.Transpose.ROTATE_270,Image.Transpose.FLIP_LEFT_RIGHT,
                                                       Image.Transpose.TRANSPOSE,Image.Transpose.TRANSVERSE,
                                                       Image.Transpose.FLIP_TOP_BOTTOM)]
            hashes=[signature(im)]+[signature(v) for v in variants]
        records.append((row, hashes))
    candidates=[]
    for i,(a,ha) in enumerate(records):
        for b,hb in records[i+1:]:
            distance=min((ha[0]^h).bit_count() for h in hb)
            if distance <= 8:
                candidates.append({'a':a['sample_id'],'b':b['sample_id'],
                                   'a_scene':a['scene_id'],'b_scene':b['scene_id'],
                                   'a_split':a['project_split'],'b_split':b['project_split'],
                                   'phash_hamming_63':distance,
                                   'cross_project_split':a['project_split']!=b['project_split']})
    candidates.sort(key=lambda c:(c['phash_hamming_63'],c['a'],c['b']))
    args.output.mkdir(parents=True,exist_ok=True)
    write_json(args.output/'similarity.json',{'manifest_sha256':sha256(args.manifest),
               'method':'63 non-DC DCT pHash bits; full frame; all 8 dihedral variants; Hamming <=8 candidates',
               'unique_clean_images':len(records),'candidate_count':len(candidates),'candidates':candidates,
               'limits':'Does not exclude arbitrary crops, nearby video frames or semantic duplicates; no image metric or model output used.'})
    # Human screening restricted to original training data; test pixels never displayed.
    by_id={r['sample_id']:r for r in rows}
    train_candidates=[c for c in candidates if by_id[c['a']]['original_split']=='train' and by_id[c['b']]['original_split']=='train']
    if train_candidates:
        sheet=Image.new('RGB',(640,160*len(train_candidates)),'white');draw=ImageDraw.Draw(sheet)
        for i,c in enumerate(train_candidates):
            for j,key in enumerate(('a','b')):
                row=by_id[c[key]]
                with Image.open(args.root/row['gt_path']) as im:
                    im.thumbnail((312,130));sheet.paste(im,(j*320,i*160+25))
                draw.text((j*320+2,i*160+3),f"{row['sample_id']} {row['project_split']} d={c['phash_hamming_63']}",fill='black')
        sheet.save(args.output/'train_candidates.png')
    print('Unique clean:',len(records),'near-duplicate candidates:',len(candidates),'training candidates:',len(train_candidates))


if __name__=='__main__':
    main()
