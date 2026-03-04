#!/usr/bin/env python3
"""Train configured models and run evaluation."""

import argparse
import logging
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import json
import datetime
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import cv2
from pathlib import Path
from torch import optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from unet import create_model
from utils.data_loading_l2_fixed import UnifiedDatasetL2
from utils.dice_score import dice_loss
from utils.custom_collate import custom_collate_fn
from utils.tolerance_metrics_enhanced import calculate_enhanced_tolerance_metrics
from config.l2_config import get_l2_order, L2_CODE_TO_RGB
from metrics import (
    calculate_dice,
    calculate_dice_weighted,
    calculate_accuracy_simple,
)

RESULTS_BASE = Path('results')

dir_satellite = Path('./data/train_imgs/')
dir_mask = Path('./data/train_masks/')
dir_test_satellite = Path('./data/test_imgs/')
dir_test_mask = Path('./data/test_masks/')

# 5 models: baseline UNet + 4 adaptive variants (soft, balanced, strong, ultra_strong) with one art style
EXPERIMENTS = [
    {'style': 'default', 'name': 'unet_baseline', 'model_type': 'unet'},
    {'style': 'art', 'name': 'unet_adaptive_soft_style', 'model_type': 'unet-adaptive'},
    {'style': 'art', 'name': 'unet_adaptive_balanced', 'model_type': 'unet-adaptive'},
    {'style': 'art', 'name': 'unet_adaptive_strong_style', 'model_type': 'unet-adaptive'},
    {'style': 'art', 'name': 'unet_adaptive_ultra_strong', 'model_type': 'unet-adaptive'},
]

def get_experiment_params(exp):
    """Return training hyperparameters for each experiment."""
    if exp['model_type'] == 'unet':
        return {
            'epochs': 300,
            'batch_size': 8,
            'lr': 1e-05,
            'scale': 1.0,
            'val_percent': 10.0,
            'style_gamma': 1.2,
            'style_temperature': 0.6,
            'adaptive_scale': 1.0,
            'detail_weights_init': 'ones',
        }
    name = exp['name']
    if 'soft_style' in name:
        return {'epochs': 300, 'batch_size': 4, 'lr': 1e-05, 'scale': 1.0, 'val_percent': 10.0,
                'style_gamma': 1.0, 'style_temperature': 1.0, 'adaptive_scale': 0.8, 'detail_weights_init': 'uniform'}
    if 'balanced' in name:
        return {'epochs': 300, 'batch_size': 4, 'lr': 1e-05, 'scale': 1.0, 'val_percent': 10.0,
                'style_gamma': 1.2, 'style_temperature': 0.6, 'adaptive_scale': 1.0, 'detail_weights_init': 'ones'}
    if 'strong_style' in name:
        return {'epochs': 300, 'batch_size': 4, 'lr': 1e-05, 'scale': 1.0, 'val_percent': 10.0,
                'style_gamma': 1.5, 'style_temperature': 0.4, 'adaptive_scale': 1.2, 'detail_weights_init': 'random'}
    return {'epochs': 300, 'batch_size': 4, 'lr': 1e-05, 'scale': 1.0, 'val_percent': 10.0,
            'style_gamma': 1.5, 'style_temperature': 0.4, 'adaptive_scale': 1.2, 'detail_weights_init': 'random'}


def create_colormap_mask_l2(mask_array, l2_order):
    """클래스 인덱스 -> L2 코드 -> RGB (가시화)."""
    colored = np.zeros((*mask_array.shape, 3), dtype=np.uint8)
    for class_id in range(len(l2_order)):
        l2_code = l2_order[class_id]
        rgb = L2_CODE_TO_RGB.get(l2_code, (128, 128, 128))
        colored[mask_array == class_id] = rgb
    return colored


def create_colormap_mask(mask_array, n_classes):
    colors = plt.cm.Set3(np.linspace(0, 1, n_classes))
    colored_mask = np.zeros((*mask_array.shape, 3), dtype=np.uint8)
    for class_id in range(n_classes):
        mask = (mask_array == class_id)
        colored_mask[mask] = (colors[class_id][:3] * 255).astype(np.uint8)
    return colored_mask


def save_training_visualization(images, true_masks, pred_masks, model_type, epoch, batch_idx,
                                 output_dir, n_classes, l2_order, art_images=None, model=None):
    vis_dir = output_dir / "training_visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)
    img = images[0].cpu().numpy().transpose(1, 2, 0)
    img = (img * 255).astype(np.uint8)
    if img.shape[2] == 4:
        img = img[:, :, :3]
    true_mask = true_masks[0].cpu().numpy()
    pred_mask = pred_masks[0].argmax(dim=0).cpu().numpy()
    true_colored = create_colormap_mask_l2(true_mask, l2_order)
    pred_colored = create_colormap_mask_l2(pred_mask, l2_order)
    if model_type == "unet":
        grid_img = np.hstack([img, pred_colored, true_colored])
    else:
        art_img = art_images[0].cpu().numpy().transpose(1, 2, 0)
        art_img = (art_img * 255).astype(np.uint8)
        art_img = cv2.resize(art_img, (img.shape[1], img.shape[0]))
        try:
            from utils.style_transfer_utils import create_artified_satellite
            artified_img = create_artified_satellite(images[0:1], art_images[0:1], model)
            artified_img = artified_img[0].cpu().numpy().transpose(1, 2, 0)
            artified_img = (artified_img * 255).astype(np.uint8)
        except Exception:
            artified_img = img
        grid_img = np.hstack([img, art_img, artified_img, pred_colored, true_colored])
    cv2.imwrite(str(vis_dir / f"epoch_{epoch:02d}_batch_{batch_idx:04d}.png"),
                cv2.cvtColor(grid_img, cv2.COLOR_RGB2BGR))


def plot_training_curves(training_log, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(training_log['epochs'], training_log['train_losses'], 'b-', lw=2, label='Train Loss')
    axes[0].set_title('Training Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].legend()
    axes[0].grid(True)
    axes[1].plot(training_log['epochs'], training_log['learning_rates'], 'red', lw=2, label='LR')
    axes[1].set_title('Learning Rate')
    axes[1].set_xlabel('Epoch')
    axes[1].legend()
    axes[1].grid(True)
    axes[1].set_yscale('log')
    plt.tight_layout()
    plt.savefig(output_dir / 'training_curves_comprehensive.png', dpi=150, bbox_inches='tight')
    plt.close()


def _compute_minor_classes(dataset, n_classes, threshold=0.10):
    counts = np.zeros(n_classes, dtype=np.int64)
    for i in tqdm(range(len(dataset)), desc='Class stats', unit='img'):
        mask = dataset[i]['mask']
        if isinstance(mask, torch.Tensor):
            mask = mask.cpu().numpy()
        counts += np.bincount(mask.ravel(), minlength=n_classes)
    total = counts.sum()
    if total == 0:
        return set(), np.zeros(n_classes, dtype=np.float64)
    freq = counts.astype(np.float64) / float(total)
    minor = {int(i) for i, f in enumerate(freq) if f < threshold}
    return minor, freq


def _predict(model, model_type, images, art_images=None):
    if model_type == 'unet':
        return model(images)
    return model(images, art_images)[0]


def _tta_predict(model, model_type, images, art_images, mode='basic'):
    """TTA: average softmax logits over geometric augmentations. mode: 'basic' (3 views) or 'full' (8 views). Returns (B,C,H,W) probs."""
    def run_and_softmax(imgs, art=None):
        out = _predict(model, model_type, imgs, art)
        return F.softmax(out, dim=1)

    probs_list = []
    # original
    p0 = run_and_softmax(images, art_images if model_type != 'unet' else None)
    probs_list.append(p0)

    if mode == 'basic':
        # hflip
        im_h = torch.flip(images, [3])
        art_h = torch.flip(art_images, [3]) if model_type != 'unet' else None
        p1 = run_and_softmax(im_h, art_h)
        probs_list.append(torch.flip(p1, [3]))
        # rot90
        im_r = torch.rot90(images, k=1, dims=[2, 3])
        art_r = torch.rot90(art_images, k=1, dims=[2, 3]) if model_type != 'unet' else None
        p2 = run_and_softmax(im_r, art_r)
        probs_list.append(torch.rot90(p2, k=-1, dims=[2, 3]))
    else:
        # full: 4 rotations + same 4 with hflip (8 views)
        for rot_k in (1, 2, 3):
            im_r = torch.rot90(images, k=rot_k, dims=[2, 3])
            art_r = torch.rot90(art_images, k=rot_k, dims=[2, 3]) if model_type != 'unet' else None
            pr = run_and_softmax(im_r, art_r)
            probs_list.append(torch.rot90(pr, k=-rot_k, dims=[2, 3]))
        im_h = torch.flip(images, [3])
        art_h = torch.flip(art_images, [3]) if model_type != 'unet' else None
        probs_list.append(torch.flip(run_and_softmax(im_h, art_h), [3]))
        for rot_k in (1, 2, 3):
            im_hr = torch.flip(torch.rot90(images, k=rot_k, dims=[2, 3]), [3])
            art_hr = torch.flip(torch.rot90(art_images, k=rot_k, dims=[2, 3]), [3]) if model_type != 'unet' else None
            pr = run_and_softmax(im_hr, art_hr)
            probs_list.append(torch.flip(torch.rot90(pr, k=-rot_k, dims=[2, 3]), [3]))

    return sum(probs_list) / len(probs_list)


def _get_unique_experiment_dir(style, name):
    """Return a non-conflicting run directory path."""
    style_dir = RESULTS_BASE / ('default' if style == 'default' else style)
    style_dir.mkdir(parents=True, exist_ok=True)
    run_name = name
    suffix = 2
    while (style_dir / run_name).exists():
        run_name = f"{name}_{suffix}"
        suffix += 1
    if run_name != name:
        logging.info(f'  Existing run found, using new run name: {run_name}')
    return style_dir / run_name


def train_one_model(exp, params, l2_order, n_classes, device, run_all=False, lr_scheduler='plateau', eval_every=None):
    """Train one experiment and save checkpoints. lr_scheduler: 'plateau' or 'cosine'. eval_every: if set (e.g. 5 or 10), evaluate on test set every N epochs and save best by test accuracy."""
    style = exp['style']
    name = exp['name']
    model_type = exp['model_type']

    experiment_dir = _get_unique_experiment_dir(style, name)
    run_name = experiment_dir.name
    if style == 'default':
        art_dir = Path('./data/art_imgs/')
    else:
        art_dir = Path(f'./data/artimage/{style}/art_imgs/')

    experiment_dir.mkdir(parents=True, exist_ok=True)

    model = create_model(model_type, n_channels=4, n_classes=n_classes, bilinear=False)
    model = model.to(memory_format=torch.channels_last)
    model_info = {
        'n_channels': model.n_channels,
        'n_classes': model.n_classes,
        'bilinear': model.bilinear,
        'total_parameters': sum(p.numel() for p in model.parameters()),
    }
    model.to(device)

    if model_type == 'unet-adaptive':
        with torch.no_grad():
            model.style_gamma.data.fill_(params['style_gamma'])
            model.style_temperature.data.fill_(params['style_temperature'])
            model.adaptive_scale.data.fill_(params['adaptive_scale'])
            if params['detail_weights_init'] == 'random':
                model.detail_weights.data = torch.randn_like(model.detail_weights.data) * 0.1 + 1.0
            elif params['detail_weights_init'] == 'uniform':
                model.detail_weights.data = torch.rand_like(model.detail_weights.data) * 2.0
            else:
                model.detail_weights.data.fill_(1.0)

    if model_type == 'unet':
        dataset = UnifiedDatasetL2.create_dataset('unet', dir_satellite, dir_mask, scale=params['scale'], l2_order=l2_order)
    else:
        dataset = UnifiedDatasetL2.create_dataset('unet-adaptive', dir_satellite, dir_mask, art_dir, scale=params['scale'], l2_order=l2_order)

    dataset_info = {
        'l2_order': l2_order,
        'total_samples': len(dataset),
        'mask_dir': str(dir_mask),
        'note': 'Fixed mask L2 1:1, no merge',
    }
    experiment_info = {
        'experiment_name': name,
        'run_name': run_name,
        'timestamp': datetime.datetime.now().isoformat(),
        'model_type': model_type,
        'style': style,
        'epochs': params['epochs'],
        'batch_size': params['batch_size'],
        'learning_rate': params['lr'],
        'scale': params['scale'],
        'validation_percent': params['val_percent'],
        'classes': n_classes,
        'art_dir': str(art_dir),
        'model_info': model_info,
        'dataset_info': dataset_info,
        'device': str(device),
    }
    with open(experiment_dir / 'experiment_info.json', 'w') as f:
        json.dump(experiment_info, f, indent=2)

    minor_classes, class_freq = _compute_minor_classes(dataset, n_classes, threshold=0.10)
    train_loader = DataLoader(
        dataset, shuffle=True, batch_size=params['batch_size'], num_workers=0, pin_memory=True, collate_fn=custom_collate_fn
    )
    logging.info(f'  Minor classes(<10%): {sorted(minor_classes)}')
    logging.info(f'  Class freq: {np.round(class_freq, 4).tolist()}')
    n_train = len(dataset)

    optimizer = optim.RMSprop(model.parameters(), lr=params['lr'], weight_decay=1e-8, momentum=0.999, foreach=True)
    if lr_scheduler == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=params['epochs'])
    else:
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.05, patience=3)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    training_log = {'epochs': [], 'train_losses': [], 'learning_rates': []}
    best_train_loss = float('inf')
    best_epoch = 0
    best_test_acc = -1.0
    test_loader = None
    if eval_every is not None:
        if model_type == 'unet':
            test_dataset = UnifiedDatasetL2.create_dataset(
                'unet', dir_test_satellite, dir_test_mask, scale=params['scale'], l2_order=l2_order, validate_masks=False
            )
        else:
            test_dataset = UnifiedDatasetL2.create_dataset(
                'unet-adaptive', dir_test_satellite, dir_test_mask, art_dir, scale=params['scale'], l2_order=l2_order, validate_masks=False
            )
        test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)
        logging.info(f'  Eval every {eval_every} epochs on test set → save best by test accuracy')

    for epoch in range(1, params['epochs'] + 1):
        model.train()
        epoch_loss = 0
        with tqdm(total=n_train, desc=f'{style}/{run_name} Epoch {epoch}/{params["epochs"]}', unit='img') as pbar:
            for batch_idx, batch in enumerate(train_loader):
                if model_type == 'unet':
                    images, true_masks = batch['image'], batch['mask']
                    art_images = None
                else:
                    images, art_images, true_masks = batch['image'], batch['art'], batch['mask']
                images = images.to(device=device, dtype=torch.float32, memory_format=torch.channels_last)
                true_masks = true_masks.to(device=device, dtype=torch.long)
                optimizer.zero_grad(set_to_none=True)
                if model_type == 'unet':
                    masks_pred = model(images)
                else:
                    art_images = art_images.to(device=device, dtype=torch.float32, memory_format=torch.channels_last)
                    masks_pred = model(images, art_images)[0]
                ce = criterion(masks_pred, true_masks)
                dl = dice_loss(
                    F.softmax(masks_pred, dim=1).float(),
                    F.one_hot(true_masks, n_classes).permute(0, 3, 1, 2).float(),
                    multiclass=True,
                )
                loss = ce + dl
                loss.backward()
                optimizer.step()

                pbar.update(images.shape[0])
                epoch_loss += loss.item()
                pbar.set_postfix(**{'loss': loss.item()})
                if batch_idx % 50 == 0 and run_all:
                    save_training_visualization(images, true_masks, masks_pred, model_type, epoch, batch_idx,
                                                experiment_dir, n_classes, l2_order, art_images, model)

        avg_train_loss = epoch_loss / len(train_loader)
        if lr_scheduler == 'cosine':
            scheduler.step()
        else:
            scheduler.step(avg_train_loss)
        current_lr = optimizer.param_groups[0]['lr']
        training_log['epochs'].append(epoch)
        training_log['train_losses'].append(avg_train_loss)
        training_log['learning_rates'].append(current_lr)

        if eval_every is not None and epoch % eval_every == 0 and test_loader is not None:
            model.eval()
            total_acc = 0.0
            n_b = 0
            with torch.no_grad():
                for batch in test_loader:
                    if model_type == 'unet':
                        imgs, true_m = batch['image'], batch['mask']
                        art_imgs = None
                    else:
                        imgs, art_imgs, true_m = batch['image'], batch['art'], batch['mask']
                    imgs = imgs.to(device=device, dtype=torch.float32, memory_format=torch.channels_last)
                    true_m = true_m.to(device=device, dtype=torch.long)
                    if model_type != 'unet':
                        art_imgs = art_imgs.to(device=device, dtype=torch.float32, memory_format=torch.channels_last)
                    pred = _predict(model=model, model_type=model_type, images=imgs, art_images=art_imgs if model_type != 'unet' else None)
                    total_acc += calculate_accuracy_simple(pred, true_m, n_classes)
                    n_b += 1
            avg_test_acc = total_acc / max(1, n_b)
            model.train()
            if avg_test_acc > best_test_acc:
                best_test_acc = avg_test_acc
                best_epoch = epoch
                torch.save(model.state_dict(), experiment_dir / 'best_model.pth')
                logging.info(f'  Epoch {epoch} test_acc={avg_test_acc:.4f} → new best, saved')
        elif eval_every is None and avg_train_loss < best_train_loss:
            best_train_loss = avg_train_loss
            best_epoch = epoch
            torch.save(model.state_dict(), experiment_dir / 'best_model.pth')

        plot_training_curves(training_log, experiment_dir)
        logging.info(f'  Epoch {epoch} loss={avg_train_loss:.4f}')

    torch.save(model.state_dict(), experiment_dir / 'last_model.pth')
    with open(experiment_dir / 'training_log_comprehensive.json', 'w') as f:
        json.dump(training_log, f, indent=2)
    summary = {'best_epoch': best_epoch, 'best_train_loss': best_train_loss}
    if eval_every is not None and best_test_acc >= 0:
        summary['best_test_accuracy'] = best_test_acc
    with open(experiment_dir / 'best_performance_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    logging.info(f'  Best epoch {best_epoch} train_loss={best_train_loss:.4f}' + (f' test_acc={best_test_acc:.4f}' if eval_every is not None and best_test_acc >= 0 else ''))
    return experiment_dir


def train_continue_extra_epochs(exp, extra_epochs, results_base, device, lr_scheduler='plateau', eval_every=None, data_root=None):
    """Load last_model.pth from existing run, train for extra_epochs more, save and return experiment_dir. data_root: if set, train/test/art paths are under this root."""
    style = exp['style']
    name = exp['name']
    model_type = exp['model_type']
    base = Path(results_base).resolve()
    experiment_dir = base / ('default' if style == 'default' else style) / name
    if not (experiment_dir / 'experiment_info.json').exists():
        logging.warning(f'Skip continue {style}/{name}: no experiment_info.json')
        return None
    with open(experiment_dir / 'experiment_info.json', 'r') as f:
        info = json.load(f)
    l2_order = info['dataset_info']['l2_order']
    n_classes = len(l2_order)
    dr = Path(data_root).resolve() if data_root else None
    if dr is not None:
        dir_sat = dr / 'train_imgs'
        dir_msk = dr / 'train_masks'
        dir_tsat = dr / 'test_imgs'
        dir_tmsk = dr / 'test_masks'
        art_dir = dr / 'art_imgs' if style == 'default' else dr / 'artimage' / style / 'art_imgs'
    else:
        dir_sat = dir_satellite
        dir_msk = dir_mask
        dir_tsat = dir_test_satellite
        dir_tmsk = dir_test_mask
        art_dir = Path('./data/art_imgs/') if style == 'default' else Path(f'./data/artimage/{style}/art_imgs/')

    params = get_experiment_params(exp)
    model = create_model(model_type, n_channels=4, n_classes=n_classes, bilinear=False)
    model = model.to(memory_format=torch.channels_last)
    ckpt_path = experiment_dir / 'last_model.pth'
    if not ckpt_path.exists():
        ckpt_path = experiment_dir / 'best_model.pth'
    if not ckpt_path.exists():
        logging.warning(f'Skip continue {style}/{name}: no last_model.pth or best_model.pth')
        return None
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict({k: v for k, v in state.items() if k not in ('epoch', 'loss', 'val_metrics', 'learning_rate')})
    model.to(device)

    if model_type == 'unet':
        dataset = UnifiedDatasetL2.create_dataset('unet', dir_sat, dir_msk, scale=params['scale'], l2_order=l2_order)
    else:
        dataset = UnifiedDatasetL2.create_dataset('unet-adaptive', dir_sat, dir_msk, art_dir, scale=params['scale'], l2_order=l2_order)
    train_loader = DataLoader(
        dataset, shuffle=True, batch_size=params['batch_size'], num_workers=0, pin_memory=True, collate_fn=custom_collate_fn
    )
    n_train = len(dataset)

    optimizer = optim.RMSprop(model.parameters(), lr=params['lr'], weight_decay=1e-8, momentum=0.999, foreach=True)
    if lr_scheduler == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=extra_epochs)
    else:
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.05, patience=3)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    training_log = {'epochs': [], 'train_losses': [], 'learning_rates': []}
    try:
        with open(experiment_dir / 'training_log_comprehensive.json', 'r') as f:
            existing = json.load(f)
        training_log['epochs'] = list(existing.get('epochs', []))
        training_log['train_losses'] = list(existing.get('train_losses', []))
        training_log['learning_rates'] = list(existing.get('learning_rates', []))
    except Exception:
        pass
    start_epoch_offset = len(training_log['epochs'])
    best_train_loss = float('inf')
    best_epoch = start_epoch_offset
    best_test_acc = -1.0
    test_loader = None
    if eval_every is not None:
        if model_type == 'unet':
            test_dataset = UnifiedDatasetL2.create_dataset(
                'unet', dir_tsat, dir_tmsk, scale=params['scale'], l2_order=l2_order, validate_masks=False
            )
        else:
            test_dataset = UnifiedDatasetL2.create_dataset(
                'unet-adaptive', dir_tsat, dir_tmsk, art_dir, scale=params['scale'], l2_order=l2_order, validate_masks=False
            )
        test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)

    logging.info(f'  Continue training: {extra_epochs} extra epochs (from {ckpt_path.name})')

    for epoch in range(1, extra_epochs + 1):
        model.train()
        epoch_loss = 0
        global_epoch = start_epoch_offset + epoch
        with tqdm(total=n_train, desc=f'{style}/{name} +{epoch}/{extra_epochs} (global {global_epoch})', unit='img') as pbar:
            for batch_idx, batch in enumerate(train_loader):
                if model_type == 'unet':
                    images, true_masks = batch['image'], batch['mask']
                    art_images = None
                else:
                    images, art_images, true_masks = batch['image'], batch['art'], batch['mask']
                images = images.to(device=device, dtype=torch.float32, memory_format=torch.channels_last)
                true_masks = true_masks.to(device=device, dtype=torch.long)
                optimizer.zero_grad(set_to_none=True)
                if model_type == 'unet':
                    masks_pred = model(images)
                else:
                    art_images = art_images.to(device=device, dtype=torch.float32, memory_format=torch.channels_last)
                    masks_pred = model(images, art_images)[0]
                ce = criterion(masks_pred, true_masks)
                dl = dice_loss(
                    F.softmax(masks_pred, dim=1).float(),
                    F.one_hot(true_masks, n_classes).permute(0, 3, 1, 2).float(),
                    multiclass=True,
                )
                loss = ce + dl
                loss.backward()
                optimizer.step()
                pbar.update(images.shape[0])
                epoch_loss += loss.item()
                pbar.set_postfix(**{'loss': loss.item()})

        avg_train_loss = epoch_loss / len(train_loader)
        if lr_scheduler == 'cosine':
            scheduler.step()
        else:
            scheduler.step(avg_train_loss)
        current_lr = optimizer.param_groups[0]['lr']
        training_log['epochs'].append(global_epoch)
        training_log['train_losses'].append(avg_train_loss)
        training_log['learning_rates'].append(current_lr)

        if eval_every is not None and epoch % eval_every == 0 and test_loader is not None:
            model.eval()
            total_acc = 0.0
            n_b = 0
            with torch.no_grad():
                for batch in test_loader:
                    if model_type == 'unet':
                        imgs, true_m = batch['image'], batch['mask']
                        art_imgs = None
                    else:
                        imgs, art_imgs, true_m = batch['image'], batch['art'], batch['mask']
                    imgs = imgs.to(device=device, dtype=torch.float32, memory_format=torch.channels_last)
                    true_m = true_m.to(device=device, dtype=torch.long)
                    if model_type != 'unet':
                        art_imgs = art_imgs.to(device=device, dtype=torch.float32, memory_format=torch.channels_last)
                    pred = _predict(model=model, model_type=model_type, images=imgs, art_images=art_imgs if model_type != 'unet' else None)
                    total_acc += calculate_accuracy_simple(pred, true_m, n_classes)
                    n_b += 1
            avg_test_acc = total_acc / max(1, n_b)
            model.train()
            if avg_test_acc > best_test_acc:
                best_test_acc = avg_test_acc
                best_epoch = global_epoch
                best_train_loss = avg_train_loss
                torch.save(model.state_dict(), experiment_dir / 'best_model.pth')
                logging.info(f'  +Epoch {epoch} (global {global_epoch}) test_acc={avg_test_acc:.4f} → new best, saved')
        elif eval_every is None and avg_train_loss < best_train_loss:
            best_train_loss = avg_train_loss
            best_epoch = global_epoch
            torch.save(model.state_dict(), experiment_dir / 'best_model.pth')

        plot_training_curves(training_log, experiment_dir)
        logging.info(f'  +Epoch {epoch}/{extra_epochs} (global {global_epoch}) loss={avg_train_loss:.4f}')

    torch.save(model.state_dict(), experiment_dir / 'last_model.pth')
    with open(experiment_dir / 'training_log_comprehensive.json', 'w') as f:
        json.dump(training_log, f, indent=2)
    summary = {'best_epoch': best_epoch, 'best_train_loss': best_train_loss}
    if eval_every is not None and best_test_acc >= 0:
        summary['best_test_accuracy'] = best_test_acc
    with open(experiment_dir / 'best_performance_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    logging.info(f'  Continue done. Best epoch {best_epoch} train_loss={best_train_loss:.4f}')
    return experiment_dir


def evaluate_one_v2(exp, device, img_scale=1.0, batch_size=1, experiment_dir=None, use_tta=False, tta_mode='basic', tta_scales=None, results_base=None, data_root=None):
    """Evaluate one experiment and save metrics and visual outputs. use_tta: enable TTA. tta_mode: 'basic' (3 views) or 'full' (8 views). tta_scales: list of scales for multi-scale TTA (e.g. [0.75,1.0,1.25]); None = single scale. results_base/data_root: path overrides."""
    style = exp['style']
    name = exp['name']
    model_type = exp['model_type']
    base = Path(results_base) if results_base is not None else RESULTS_BASE
    if experiment_dir is None:
        experiment_dir = base / ('default' if style == 'default' else style) / name
    if data_root is not None:
        dr = Path(data_root)
        art_dir = dr / 'art_imgs' if style == 'default' else dr / 'artimage' / style / 'art_imgs'
    else:
        art_dir = Path('./data/art_imgs/') if style == 'default' else Path(f'./data/artimage/{style}/art_imgs/')

    if not (experiment_dir / 'experiment_info.json').exists():
        logging.warning(f'Skip eval {style}/{name}: no experiment_info.json')
        return None
    with open(experiment_dir / 'experiment_info.json', 'r') as f:
        info = json.load(f)
    l2_order = info['dataset_info']['l2_order']
    n_classes = len(l2_order)

    if data_root is not None:
        test_satellite_dir = Path(data_root) / 'test_imgs'
        test_mask_dir = Path(data_root) / 'test_masks'
    else:
        test_satellite_dir = dir_test_satellite
        test_mask_dir = dir_test_mask

    if model_type == 'unet':
        test_dataset = UnifiedDatasetL2.create_dataset(
            'unet', test_satellite_dir, test_mask_dir, scale=img_scale, l2_order=l2_order, validate_masks=False
        )
    else:
        test_dataset = UnifiedDatasetL2.create_dataset(
            'unet-adaptive', test_satellite_dir, test_mask_dir, art_dir, scale=img_scale, l2_order=l2_order, validate_masks=False
        )
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    model = create_model(model_type, n_channels=4, n_classes=n_classes, bilinear=False)
    best_path = experiment_dir / 'best_model.pth'
    if not best_path.exists():
        logging.warning(f'Skip eval {style}/{name}: no best_model.pth')
        return None
    state = torch.load(best_path, map_location=device)
    model.load_state_dict({k: v for k, v in state.items() if k not in ('epoch', 'loss', 'val_metrics', 'learning_rate')})
    model.to(device)
    model.eval()

    output_dir = experiment_dir / ('evaluation_results_tta_final' if use_tta else 'evaluation_results_final')
    output_dir.mkdir(parents=True, exist_ok=True)
    results_json_name = 'evaluation_results_tta_final.json' if use_tta else 'evaluation_results_final.json'
    vis_dir = output_dir / 'grid_visualizations'
    pred_dir = output_dir / 'prediction_masks'
    vis_dir.mkdir(exist_ok=True)
    pred_dir.mkdir(exist_ok=True)

    total_dice = total_dice_weighted = total_acc = 0.0
    total_b1 = total_b2 = total_b3 = 0.0
    num_batches = 0
    full_name = f"{style}_{name}" if style != 'default' else f"default_{name}"
    scales = tta_scales if (use_tta and tta_scales) else [1.0]
    if use_tta:
        logging.info('  TTA enabled: mode=%s views=%s, scales=%s', tta_mode, '8' if tta_mode == 'full' else '3', scales)
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            images = batch['image']
            true_masks = batch['mask']
            art_images = batch.get('art')
            images = images.to(device=device, dtype=torch.float32, memory_format=torch.channels_last)
            true_masks = true_masks.to(device=device, dtype=torch.long)
            if model_type != 'unet':
                art_images = art_images.to(device=device, dtype=torch.float32, memory_format=torch.channels_last)
            if use_tta:
                B, C, H, W = images.shape[0], n_classes, images.shape[2], images.shape[3]
                prob_acc = None
                for s in scales:
                    if abs(s - 1.0) < 1e-5:
                        im = images
                        art = art_images
                    else:
                        new_h, new_w = int(round(H * s)), int(round(W * s))
                        im = F.interpolate(images, size=(new_h, new_w), mode='bilinear', align_corners=False)
                        art = F.interpolate(art_images, size=(new_h, new_w), mode='bilinear', align_corners=False) if model_type != 'unet' else None
                    probs_s = _tta_predict(model, model_type, im, art, mode=tta_mode)
                    if abs(s - 1.0) >= 1e-5:
                        probs_s = F.interpolate(probs_s, size=(H, W), mode='bilinear', align_corners=False)
                    if prob_acc is None:
                        prob_acc = probs_s
                    else:
                        prob_acc = prob_acc + probs_s
                pred = prob_acc / len(scales)
            else:
                pred = _predict(
                    model=model,
                    model_type=model_type,
                    images=images,
                    art_images=art_images if model_type != 'unet' else None,
                )
                pred = F.softmax(pred, dim=1)
            total_dice += calculate_dice(pred, true_masks, n_classes)
            total_dice_weighted += calculate_dice_weighted(pred, true_masks, n_classes)
            total_acc += calculate_accuracy_simple(pred, true_masks, n_classes)
            tol = calculate_enhanced_tolerance_metrics(
                pred.argmax(dim=1), true_masks, n_classes, buffer_sizes=[1, 2, 3], morph_kernels=[3, 5], fuzzy_tolerance=0.1
            )
            total_b1 += tol['buffer_1']
            total_b2 += tol['buffer_2']
            total_b3 += tol['buffer_3']
            num_batches += 1

            for i in range(images.shape[0]):
                img_idx = batch_idx * batch_size + i
                if img_idx >= len(test_dataset):
                    break
                sid = getattr(test_dataset, 'satellite_ids', None) or getattr(test_dataset, 'ids', None)
                image_name = sid[img_idx] if sid is not None else f'image_{img_idx:04d}'
                img = images[i].cpu().numpy().transpose(1, 2, 0)
                if img.shape[2] == 4:
                    img = img[:, :, :3]
                img = (img * 255).astype(np.uint8)
                true_np = true_masks[i].cpu().numpy()
                pred_np = pred.argmax(dim=1)[i].cpu().numpy()
                true_colored = create_colormap_mask_l2(true_np, l2_order)
                pred_colored = create_colormap_mask_l2(pred_np, l2_order)
                cv2.imwrite(str(pred_dir / f'{image_name}_pred_mask.png'), cv2.cvtColor(pred_colored, cv2.COLOR_RGB2BGR))
                if model_type == 'unet':
                    grid = np.hstack([img, np.ones_like(img) * 255, np.ones_like(img) * 255, pred_colored, true_colored])
                else:
                    art_np = art_images[i].cpu().numpy().transpose(1, 2, 0)
                    art_np = (art_np * 255).astype(np.uint8)
                    art_np = cv2.resize(art_np, (img.shape[1], img.shape[0]))
                    try:
                        from utils.style_transfer_utils import create_artified_satellite
                        artified = create_artified_satellite(images[i:i+1], art_images[i:i+1], model)
                        artified = artified[0].cpu().numpy().transpose(1, 2, 0)
                        artified = (artified * 255).astype(np.uint8)
                    except Exception:
                        artified = img
                    grid = np.hstack([img, art_np, artified, pred_colored, true_colored])
                cv2.imwrite(str(vis_dir / f'{image_name}_grid.png'), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))

    if num_batches == 0:
        return None
    n = num_batches
    metrics = {
        'dice_score': total_dice / n,
        'dice_score_weighted': total_dice_weighted / n,
        'accuracy': total_acc / n,
        'buffer_1': total_b1 / n, 'buffer_2': total_b2 / n, 'buffer_3': total_b3 / n,
    }
    results = {
        'experiment_name': name,
        'run_name': experiment_dir.name,
        'style': style,
        'model_type': model_type,
        'metrics': metrics,
        'num_test_images': len(test_dataset),
        'num_batches': num_batches,
        'image_scale': img_scale,
        'batch_size': batch_size,
    }
    with open(output_dir / results_json_name, 'w') as f:
        json.dump(results, f, indent=2)
    logging.info(
        f'  Eval {style}/{experiment_dir.name}: '
        f'dice={metrics["dice_score"]:.4f} '
        f'dice_weighted={metrics["dice_score_weighted"]:.4f} '
        f'acc={metrics["accuracy"]:.4f}'
    )
    return results


def main():
    parser = argparse.ArgumentParser(description='Train 5 models (baseline UNet + soft/balanced/strong/ultra_strong adaptive) -> results, then evaluate.')
    parser.add_argument('--index', type=int, default=None, help='Run only this experiment index (0-4).')
    parser.add_argument('--indices', type=str, default=None, help='Comma-separated indices to run, e.g. 0,2,4. Overrides --index.')
    parser.add_argument('--no-viz', action='store_true', help='Skip saving training visualization images')
    parser.add_argument('--skip-train', action='store_true', help='Skip training, only run evaluation')
    parser.add_argument('--skip-eval', action='store_true', help='Skip evaluation after training')
    parser.add_argument('--img-scale', type=float, default=1.0, help='Evaluation image scale')
    parser.add_argument('--batch-size', type=int, default=1, help='Evaluation batch size')
    parser.add_argument('--lr-scheduler', choices=['plateau', 'cosine'], default='plateau',
                        help='LR scheduler: plateau (default) or cosine annealing')
    parser.add_argument('--tta', action='store_true', help='Test-time augmentation: average over geometric views (and optional scales)')
    parser.add_argument('--tta-mode', choices=['basic', 'full'], default='basic',
                        help='TTA views: basic=3 (orig+hflip+rot90), full=8 (4 rotations × 2 flips). Default: basic.')
    parser.add_argument('--tta-scales', type=str, default=None, metavar='S1,S2,...',
                        help='Multi-scale TTA scales, e.g. 0.75,1.0,1.25 (default: single scale 1.0). Use with --tta.')
    parser.add_argument('--eval-every', type=int, default=None, metavar='N',
                        help='Every N epochs evaluate on test set and save best model by test accuracy (default: save by train loss only)')
    parser.add_argument('--results-base', type=str, default=None,
                        help='Path to results root (default: results). Use e.g. ../results when models are elsewhere.')
    parser.add_argument('--data-root', type=str, default=None,
                        help='Path to data root containing test_imgs/ and test_masks/ (default: current dir). Use e.g. . or ../unet-adaptive-style when test data is elsewhere.')
    parser.add_argument('--continue', dest='do_continue', action='store_true',
                        help='After training and evaluation, add extra epochs (see --extra-epochs) then re-evaluate.')
    parser.add_argument('--extra-epochs', type=int, default=100, metavar='N',
                        help='When --continue: train N more epochs then re-run evaluation (default: 100).')
    args = parser.parse_args()

    if args.indices:
        indices = [int(x.strip()) for x in args.indices.split(',') if x.strip()]
    elif args.index is not None:
        indices = [args.index]
    else:
        indices = list(range(len(EXPERIMENTS)))

    log_format = '%(asctime)s - %(levelname)s: %(message)s'
    log_file = Path('train_log.txt')
    logging.basicConfig(level=logging.INFO, format=log_format)
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(logging.StreamHandler(sys.stdout))
    fh = logging.FileHandler(log_file, encoding='utf-8')
    fh.setFormatter(logging.Formatter(log_format))
    root.addHandler(fh)
    logging.info(f'Log file: {log_file.absolute()} (tail -f {log_file})')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cuda_available = torch.cuda.is_available()
    if cuda_available:
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        logging.info(f'Using device: {device} ({gpu_name}, {gpu_mem:.1f} GB)')
    else:
        logging.warning('CUDA not available. Training on CPU. Use: conda activate unet-unified then run (do NOT use conda run).')
    l2_order = get_l2_order()
    n_classes = len(l2_order)

    results_base = Path(args.results_base) if args.results_base else RESULTS_BASE
    results_base = results_base.resolve()
    data_root = Path(args.data_root).resolve() if args.data_root else None
    tta_scales_list = None
    if args.tta_scales:
        tta_scales_list = [float(x.strip()) for x in args.tta_scales.split(',') if x.strip()]
    if data_root is not None:
        logging.info(f'Data root (test imgs/masks): {data_root}')
    logging.info(f'Results base: {results_base}')
    logging.info(f'Fixed mask dir: {dir_mask}')
    logging.info(f'L2_ORDER (n_classes={n_classes}): {l2_order}')
    logging.info(f'Running experiments: indices {indices}')

    for i in indices:
        if i < 0 or i >= len(EXPERIMENTS):
            logging.warning(f'Invalid index {i}, skip')
            continue
        exp = EXPERIMENTS[i]
        experiment_dir = None
        if not args.skip_train:
            if not dir_mask.exists():
                logging.error(f'Mask directory not found: {dir_mask}')
                sys.exit(1)
            params = get_experiment_params(exp)
            logging.info(f'[{i+1}/{len(EXPERIMENTS)}] Train {exp["style"]}/{exp["name"]} ({exp["model_type"]})')
            experiment_dir = train_one_model(exp, params, l2_order, n_classes, device, run_all=not args.no_viz, lr_scheduler=args.lr_scheduler, eval_every=args.eval_every)
            logging.info(f'  -> Training done. Running evaluation with best model...')
        if not args.skip_eval:
            logging.info(f'[{i+1}/{len(EXPERIMENTS)}] Eval (best) {exp["style"]}/{exp["name"]}')
            evaluate_one_v2(
                exp,
                device,
                img_scale=args.img_scale,
                batch_size=args.batch_size,
                experiment_dir=experiment_dir,
                use_tta=args.tta,
                tta_mode=args.tta_mode,
                tta_scales=tta_scales_list,
                results_base=results_base,
                data_root=data_root,
            )
    if not args.skip_train:
        logging.info('All training done. best_model.pth / last_model.pth saved under results/')
    if not args.skip_eval:
        logging.info('All evaluation done. results/<style>/<run_name>/evaluation_results_final/')

    if not args.skip_eval:
        run_performance_comparison(results_base=results_base)

    if args.do_continue and args.extra_epochs > 0:
        logging.info('Continue phase: adding %d extra epochs per experiment then re-evaluating.', args.extra_epochs)
        for i in indices:
            if i < 0 or i >= len(EXPERIMENTS):
                continue
            exp = EXPERIMENTS[i]
            logging.info(f'[{i+1}/{len(EXPERIMENTS)}] Continue + re-eval {exp["style"]}/{exp["name"]}')
            experiment_dir = train_continue_extra_epochs(
                exp, args.extra_epochs, results_base, device,
                lr_scheduler=args.lr_scheduler, eval_every=args.eval_every, data_root=data_root
            )
            if experiment_dir is None:
                continue
            evaluate_one_v2(
                exp, device,
                img_scale=args.img_scale, batch_size=args.batch_size,
                experiment_dir=experiment_dir, use_tta=args.tta,
                tta_mode=args.tta_mode, tta_scales=tta_scales_list,
                results_base=results_base, data_root=data_root,
            )
        run_performance_comparison(results_base=results_base)
        logging.info('Continue phase done.')

    logging.info('Done.')


def run_performance_comparison(results_base=None):
    """Build a comparison CSV from all evaluated runs. results_base: override path to results root."""
    import csv
    base = Path(results_base) if results_base is not None else RESULTS_BASE
    out_path = base / 'model_performance_comparison.csv'
    rows = []
    style_dirs = [base / 'default', base / 'art']
    for style_dir in style_dirs:
        if not style_dir.is_dir():
            continue
        style = style_dir.name
        for run_dir in sorted(style_dir.iterdir()):
            if not run_dir.is_dir():
                continue
            json_path = run_dir / 'evaluation_results_tta_final' / 'evaluation_results_tta_final.json'
            if not json_path.exists():
                json_path = run_dir / 'evaluation_results_final' / 'evaluation_results_final.json'
            if not json_path.exists():
                continue
            with open(json_path, 'r') as f:
                data = json.load(f)
            m = data.get('metrics', {})
            run_name = data.get('run_name', run_dir.name)
            rows.append({
                'order': len(rows) + 1,
                'style': style,
                'model_name': run_name,
                'model_type': data.get('model_type', ''),
                'dice_score': round(m.get('dice_score', 0), 4),
                'dice_score_weighted': round(m.get('dice_score_weighted', 0), 4),
                'accuracy': round(m.get('accuracy', 0), 4),
                'buffer_1': round(m.get('buffer_1', 0), 4),
                'buffer_2': round(m.get('buffer_2', 0), 4),
                'buffer_3': round(m.get('buffer_3', 0), 4),
                'num_test_images': data.get('num_test_images', 0),
            })
    if not rows:
        logging.warning('No evaluation results found for performance comparison.')
        return
    base.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    logging.info(f'Performance comparison saved: {out_path}')
    by_dice = sorted(rows, key=lambda x: x['dice_score'], reverse=True)
    logging.info('Top 5 by Dice: ' + ', '.join(f"{r['style']}/{r['model_name']}({r['dice_score']:.4f})" for r in by_dice[:5]))


if __name__ == '__main__':
    main()
