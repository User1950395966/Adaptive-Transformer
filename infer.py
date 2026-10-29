"""CPU full-image inference. A trained checkpoint is required."""
import argparse
import time
from pathlib import Path

from PIL import Image
import torch

from common import build_model, load_checkpoint, predict, provenance, read_rgb, sha256, to_uint8, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    model = build_model()
    checkpoint = load_checkpoint(model, args.weights)
    paths = [args.input] if args.input.is_file() else sorted(p for p in args.input.iterdir() if p.suffix.lower() in ('.png', '.jpg', '.jpeg'))
    if not paths or len({p.stem for p in paths}) != len(paths):
        raise ValueError('No inputs or colliding output names')
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in paths:
        image = read_rgb(path)
        start = time.perf_counter()
        result, padding = predict(model, image)
        seconds = time.perf_counter() - start
        target = args.output / (path.stem + '.png')
        Image.fromarray(to_uint8(result)).save(target)
        rows.append({'input': str(path.resolve()), 'input_sha256': sha256(path), 'output': str(target.resolve()),
                     'output_sha256': sha256(target), 'cpu_model_and_preprocess_seconds': seconds, **padding})
    write_json(args.output / 'inference.json', {**provenance(), 'checkpoint': checkpoint,
               'threads': args.threads, 'protocol': 'full_image_rgb_pad8_clamp_round_even_png', 'images': rows})
    print(f'Completed {len(rows)} CPU images; metadata: {args.output / "inference.json"}')


if __name__ == '__main__':
    main()
