import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from main import build_model, create_datasets, load_config
from engine.test import test_model
from utils.logger import get_logger, save_json
from utils.visualization import save_confusion_matrix_plot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint_isic', type=str, default=None)
    parser.add_argument('--checkpoint_pad', type=str, default=None)
    args = parser.parse_args()
    logger = get_logger()
    config = load_config(args.config)
    device = torch.device('cuda' if torch.cuda.is_available() and config['device'] == 'cuda' else 'cpu')
    _, _, test_pad, class_names_pad, metadata_dim_pad = create_datasets(config, 'pad')
    model_from_isic = build_model(config, 'pad', metadata_dim_pad).to(device)
    if args.checkpoint_isic:
        model_from_isic.load_state_dict(torch.load(args.checkpoint_isic, map_location=device), strict=False)
    res_isic_to_pad = test_model(model_from_isic, DataLoader(test_pad, batch_size=config['training']['batch_size'], shuffle=False), device, class_names_pad)
    _, _, test_isic, class_names_isic, metadata_dim_isic = create_datasets(config, 'isic')
    model_from_pad = build_model(config, 'isic', metadata_dim_isic).to(device)
    if args.checkpoint_pad:
        model_from_pad.load_state_dict(torch.load(args.checkpoint_pad, map_location=device), strict=False)
    res_pad_to_isic = test_model(model_from_pad, DataLoader(test_isic, batch_size=config['training']['batch_size'], shuffle=False), device, class_names_isic)
    out_dir = Path(config['output_dir']) / 'cross_dataset'
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json({'isic_to_pad': res_isic_to_pad['metrics'], 'pad_to_isic': res_pad_to_isic['metrics']}, str(out_dir / 'cross_dataset_metrics.json'))
    save_confusion_matrix_plot(res_isic_to_pad['confusion_matrix'], class_names_pad, str(out_dir / 'cm_isic_to_pad.png'), 'Train ISIC -> Test PAD')
    save_confusion_matrix_plot(res_pad_to_isic['confusion_matrix'], class_names_isic, str(out_dir / 'cm_pad_to_isic.png'), 'Train PAD -> Test ISIC')
    logger.info(f'Saved cross-dataset results to {out_dir}')


if __name__ == '__main__':
    main()
