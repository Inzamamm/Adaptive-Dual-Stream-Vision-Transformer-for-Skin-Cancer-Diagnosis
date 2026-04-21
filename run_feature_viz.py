import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from main import build_model, create_datasets, load_config
from engine.test import test_model
from utils.visualization import save_pca_plot, save_tsne_plot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--dataset', required=True, choices=['isic', 'pad'])
    parser.add_argument('--checkpoint', required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    device = torch.device('cuda' if torch.cuda.is_available() and config['device'] == 'cuda' else 'cpu')
    _, _, test_ds, class_names, metadata_dim = create_datasets(config, args.dataset)
    model = build_model(config, args.dataset, metadata_dim).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device), strict=False)
    results = test_model(model, DataLoader(test_ds, batch_size=config['training']['batch_size'], shuffle=False), device, class_names)
    out_dir = Path(config['output_dir']) / args.dataset / 'feature_viz'
    out_dir.mkdir(parents=True, exist_ok=True)
    save_tsne_plot(results['features'], results['y_true'], class_names, str(out_dir / 'tsne.png'))
    save_pca_plot(results['features'], results['y_true'], class_names, str(out_dir / 'pca.png'))


if __name__ == '__main__':
    main()
