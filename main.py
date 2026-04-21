import argparse
from pathlib import Path

import pandas as pd
import torch
import yaml
from sklearn.model_selection import train_test_split
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset

from datasets.isic_dataset import ISICDataset
from datasets.pad_dataset import PADUFES20Dataset
from datasets.preprocessing import MetadataProcessor
from datasets.transforms import build_transforms
from engine.test import test_model
from engine.train import train_one_epoch
from engine.validate import validate
from losses.losses import ClassificationConsistencyLoss
from models.dual_stream_model import AdaptiveDualStreamModel
from utils.logger import get_logger, save_json
from utils.seed import set_seed
from utils.visualization import save_confusion_matrix_plot, save_pca_plot, save_tsne_plot


def load_config(path: str):
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def build_class_names(dataset_name: str):
    if dataset_name == 'isic':
        return ['MEL', 'NV', 'BCC', 'AK', 'BKL', 'DF', 'VASC', 'SCC']
    return ['MEL', 'BCC', 'SCC', 'NV', 'SK', 'AK']


def create_datasets(config, dataset_name: str):
    data_cfg = config['data'][dataset_name]
    class_names = build_class_names(dataset_name)
    if dataset_name == 'isic':
        dummy_meta_dim = 1
        full_dataset = ISICDataset(data_cfg['csv_path'], data_cfg['image_root'], data_cfg['image_col'], data_cfg['label_col'], class_names, transform=build_transforms(config, True), dummy_meta_dim=dummy_meta_dim)
        metadata_dim = dummy_meta_dim
        base_eval = ISICDataset(data_cfg['csv_path'], data_cfg['image_root'], data_cfg['image_col'], data_cfg['label_col'], class_names, transform=build_transforms(config, False), dummy_meta_dim=dummy_meta_dim)
    else:
        df = pd.read_csv(data_cfg['csv_path'])
        metadata_cols = data_cfg['metadata_columns']
        numeric_cols = [c for c in metadata_cols if pd.api.types.is_numeric_dtype(df[c])]
        categorical_cols = [c for c in metadata_cols if c not in numeric_cols]
        processor = MetadataProcessor(numeric_cols, categorical_cols)
        processor.fit(df)
        full_dataset = PADUFES20Dataset(data_cfg['csv_path'], data_cfg['image_root'], data_cfg['image_col'], data_cfg['label_col'], class_names, processor, transform=build_transforms(config, True))
        metadata_dim = processor.output_dim
        base_eval = PADUFES20Dataset(data_cfg['csv_path'], data_cfg['image_root'], data_cfg['image_col'], data_cfg['label_col'], class_names, processor, transform=build_transforms(config, False))
    train_idx, temp_idx = train_test_split(list(range(len(full_dataset))), test_size=0.3, random_state=config['seed'], stratify=full_dataset.df[data_cfg['label_col']])
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, random_state=config['seed'], stratify=full_dataset.df.iloc[temp_idx][data_cfg['label_col']])
    train_ds, val_ds, test_ds = Subset(full_dataset, train_idx), Subset(full_dataset, val_idx), Subset(full_dataset, test_idx)
    val_ds.dataset = base_eval
    test_ds.dataset = base_eval
    return train_ds, val_ds, test_ds, class_names, metadata_dim


def build_model(config, dataset_name: str, metadata_dim: int):
    model_cfg = config['model']
    num_classes = model_cfg['num_classes_isic'] if dataset_name == 'isic' else model_cfg['num_classes_pad']
    return AdaptiveDualStreamModel(model_cfg['image_size'], model_cfg['patch_size'], model_cfg['in_channels'], model_cfg['embed_dim'], model_cfg['image_depth'], model_cfg['metadata_depth'], model_cfg['num_heads'], model_cfg['mlp_ratio'], model_cfg['dropout'], model_cfg['attn_dropout'], num_classes, metadata_dim, model_cfg['metadata_hidden_dim'], model_cfg['use_cls_token'])


def run_training(config, dataset_name: str, checkpoint: str = None):
    logger = get_logger()
    output_dir = Path(config['output_dir']) / dataset_name
    output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(config['seed'])
    device = torch.device('cuda' if torch.cuda.is_available() and config['device'] == 'cuda' else 'cpu')
    train_ds, val_ds, test_ds, class_names, metadata_dim = create_datasets(config, dataset_name)
    train_loader = DataLoader(train_ds, batch_size=config['training']['batch_size'], shuffle=True, num_workers=config['training']['num_workers'])
    val_loader = DataLoader(val_ds, batch_size=config['training']['batch_size'], shuffle=False, num_workers=config['training']['num_workers'])
    test_loader = DataLoader(test_ds, batch_size=config['training']['batch_size'], shuffle=False, num_workers=config['training']['num_workers'])
    model = build_model(config, dataset_name, metadata_dim).to(device)
    if checkpoint:
        model.load_state_dict(torch.load(checkpoint, map_location=device), strict=False)
    optimizer = AdamW(model.parameters(), lr=config['training']['learning_rate'], weight_decay=config['training']['weight_decay'])
    criterion = ClassificationConsistencyLoss(config['training']['lambda_consistency'])
    best_auc, patience = -1.0, 0
    best_path = output_dir / 'best_model.pt'
    for epoch in range(config['training']['epochs']):
        train_stats = train_one_epoch(model, train_loader, optimizer, criterion, device, config['training']['amp'])
        val_metrics, _ = validate(model, val_loader, criterion, device, config['evaluation']['average'], len(class_names))
        logger.info(f"Epoch {epoch+1:03d} | train_loss={train_stats['loss_total']:.4f} | val_acc={val_metrics['accuracy']:.4f} | val_auc={val_metrics['auc']:.4f}")
        if val_metrics['auc'] > best_auc:
            best_auc = val_metrics['auc']
            patience = 0
            torch.save(model.state_dict(), best_path)
        else:
            patience += 1
            if patience >= config['training']['early_stopping_patience']:
                logger.info('Early stopping triggered.')
                break
    model.load_state_dict(torch.load(best_path, map_location=device))
    results = test_model(model, test_loader, device, class_names, config['evaluation']['average'])
    save_json(results['metrics'], str(output_dir / 'test_metrics.json'))
    save_json(results['classwise_accuracy'], str(output_dir / 'classwise_accuracy.json'))
    save_confusion_matrix_plot(results['confusion_matrix'], class_names, str(output_dir / 'confusion_matrix.png'), f'{dataset_name.upper()} Confusion Matrix')
    save_tsne_plot(results['features'], results['y_true'], class_names, str(output_dir / 'tsne.png'))
    save_pca_plot(results['features'], results['y_true'], class_names, str(output_dir / 'pca.png'))
    logger.info(f'Saved outputs to {output_dir}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--dataset', type=str, choices=['isic', 'pad'], required=True)
    parser.add_argument('--mode', type=str, choices=['train', 'test'], default='train')
    parser.add_argument('--checkpoint', type=str, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    run_training(config, args.dataset, checkpoint=args.checkpoint)


if __name__ == '__main__':
    main()
