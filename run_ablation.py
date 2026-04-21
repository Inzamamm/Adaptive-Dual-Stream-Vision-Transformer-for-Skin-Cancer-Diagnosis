import argparse
import copy
from pathlib import Path

import yaml

from main import run_training


def load_config(path: str):
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--dataset', required=True, choices=['isic', 'pad'])
    args = parser.parse_args()
    base = load_config(args.config)
    output_root = Path(base['output_dir'])
    variants = {
        'image_only': {'training': {'lambda_consistency': 0.0}},
        'with_consistency': {'training': {'lambda_consistency': 0.5}},
        'depth4': {'model': {'image_depth': 4}},
        'depth8': {'model': {'image_depth': 8}},
    }
    for name, updates in variants.items():
        cfg = copy.deepcopy(base)
        for section, vals in updates.items():
            cfg[section].update(vals)
        cfg['output_dir'] = str(output_root / f'ablation_{name}')
        run_training(cfg, args.dataset)


if __name__ == '__main__':
    main()
