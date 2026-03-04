# Fixed 마스크(L3 인덱스) → L2 → 클래스 인덱스 1:1 (통합 없음). GT/추론 가시화 시 L2별 구분.
# 학습 시 문제 없는 마스크만 사용: 픽셀값이 0 또는 L3 인덱스(1~33)인 샘플만 포함.

import logging
import numpy as np
import torch
from pathlib import Path
from torch.utils.data import Dataset
from PIL import Image
import random
from tqdm import tqdm

# 프로젝트 루트에서 config 로드
import sys
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from config.l2_config import L3_INDEX_TO_L2_CODE, get_l2_order

from utils.data_loading_fixed import load_image

# 허용 마스크 픽셀값: 0(배경) 또는 L3 인덱스 1~33. 이 외 값이 있으면 해당 이미지는 학습에서 제외.
VALID_MASK_VALUES = {0} | set(L3_INDEX_TO_L2_CODE.keys())


def _mask_values_ok(mask_path, mask_suffix=''):
    """마스크 파일의 모든 픽셀값이 VALID_MASK_VALUES 안에 있으면 True."""
    try:
        mask = load_image(str(mask_path))
        arr = np.asarray(mask)
        unique = set(np.unique(arr).astype(int).tolist())
        return unique <= VALID_MASK_VALUES
    except Exception as e:
        logging.warning(f'Mask check failed {mask_path}: {e}')
        return False


def preprocess(pil_img, scale, is_mask):
    w, h = pil_img.size
    newW, newH = int(scale * w), int(scale * h)
    assert newW > 0 and newH > 0
    pil_img = pil_img.resize((newW, newH), resample=Image.NEAREST if is_mask else Image.BICUBIC)
    img_ndarray = np.asarray(pil_img)
    if img_ndarray.ndim == 2 and not is_mask:
        img_ndarray = img_ndarray[np.newaxis, ...]
    elif not is_mask and img_ndarray.ndim == 3:
        img_ndarray = img_ndarray.transpose((2, 0, 1))
    if not is_mask:
        img_ndarray = img_ndarray.astype(np.float32) / 255
    return img_ndarray


class BasicDatasetL2(Dataset):
    """Fixed 마스크(L3 인덱스) → L2 → 클래스 인덱스 1:1. validate_masks=True면 문제 없는 마스크만 사용."""
    def __init__(self, images_dir, masks_dir, scale=1, mask_suffix='', l2_order=None, validate_masks=True):
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        self.scale = scale
        self.mask_suffix = mask_suffix
        self.l2_order = l2_order or get_l2_order()
        self.n_classes = len(self.l2_order)
        self.l2_to_idx = {l2: i for i, l2 in enumerate(self.l2_order)}

        satellite_files = list(self.images_dir.glob('*.TIF'))
        self.satellite_ids = [f.stem for f in sorted(satellite_files)]
        mask_files = list(self.masks_dir.glob('*.TIF'))
        self.mask_ids = [f.stem for f in sorted(mask_files)]
        self.satellite_ids = [i for i in self.satellite_ids if i in self.mask_ids]

        if validate_masks:
            valid_ids = []
            for name in tqdm(self.satellite_ids, desc='Validating train masks'):
                mask_path = self.masks_dir / f'{name}{self.mask_suffix}.TIF'
                if _mask_values_ok(mask_path, self.mask_suffix):
                    valid_ids.append(name)
                else:
                    logging.debug(f'Excluding {name}: mask has invalid pixel values')
            excluded = len(self.satellite_ids) - len(valid_ids)
            if excluded > 0:
                logging.info(f'BasicDatasetL2: excluded {excluded} samples with invalid mask values, using {len(valid_ids)} samples')
            self.satellite_ids = valid_ids

        if not self.satellite_ids:
            raise RuntimeError(f'No matching images in {images_dir} / {masks_dir} (after mask validation: only valid L3/0 values)')

        logging.info(f'BasicDatasetL2: {len(self.satellite_ids)} examples, n_classes={self.n_classes}, L2_ORDER={self.l2_order}')

    def __len__(self):
        return len(self.satellite_ids)

    def __getitem__(self, idx):
        name = self.satellite_ids[idx]
        mask_file = self.masks_dir / f'{name}{self.mask_suffix}.TIF'
        img_file = self.images_dir / f'{name}.TIF'
        mask = load_image(mask_file)
        img = load_image(img_file)
        assert img.size == mask.size, f'{name} size mismatch'
        img = preprocess(img, self.scale, is_mask=False)
        mask = preprocess(mask, self.scale, is_mask=True)
        mapped = np.zeros_like(mask, dtype=np.int64)
        for v in np.unique(mask):
            v = int(v)
            l2 = 0 if v == 0 else L3_INDEX_TO_L2_CODE.get(v, 0)
            ci = self.l2_to_idx.get(l2, 0)
            mapped[mask == v] = ci
        return {
            'image': torch.as_tensor(img.copy()).float().contiguous(),
            'mask': torch.as_tensor(mapped.copy()).long().contiguous()
        }


class StyleTransferDatasetL2(Dataset):
    """unet-adaptive용: fixed 마스크 → L2 → 클래스 인덱스 1:1. validate_masks=True면 문제 없는 마스크만 사용."""
    def __init__(self, satellite_dir, mask_dir, art_dir, scale=1, mask_suffix='', l2_order=None, validate_masks=True):
        self.satellite_dir = Path(satellite_dir)
        self.mask_dir = Path(mask_dir)
        self.art_dir = Path(art_dir)
        self.scale = scale
        self.mask_suffix = mask_suffix
        self.l2_order = l2_order or get_l2_order()
        self.n_classes = len(self.l2_order)
        self.l2_to_idx = {l2: i for i, l2 in enumerate(self.l2_order)}

        satellite_files = list(self.satellite_dir.glob('*.TIF'))
        self.satellite_ids = [f.stem for f in sorted(satellite_files)]
        mask_files = list(self.mask_dir.glob('*.TIF'))
        self.mask_ids = [f.stem for f in sorted(mask_files)]
        self.satellite_ids = [i for i in self.satellite_ids if i in self.mask_ids]

        if validate_masks:
            valid_ids = []
            for name in tqdm(self.satellite_ids, desc='Validating train masks'):
                mask_path = self.mask_dir / f'{name}{self.mask_suffix}.TIF'
                if _mask_values_ok(mask_path, self.mask_suffix):
                    valid_ids.append(name)
                else:
                    logging.debug(f'Excluding {name}: mask has invalid pixel values')
            excluded = len(self.satellite_ids) - len(valid_ids)
            if excluded > 0:
                logging.info(f'StyleTransferDatasetL2: excluded {excluded} samples with invalid mask values, using {len(valid_ids)} samples')
            self.satellite_ids = valid_ids

        art_files = list(self.art_dir.glob('*.jpg'))
        self.art_ids = [f.stem for f in sorted(art_files)]
        if not self.satellite_ids:
            raise RuntimeError('No matching satellite/mask (after mask validation: only valid L3/0 values)')
        logging.info(f'StyleTransferDatasetL2: {len(self.satellite_ids)} examples, n_classes={self.n_classes}')

    def __len__(self):
        return len(self.satellite_ids)

    def __getitem__(self, idx):
        name = self.satellite_ids[idx]
        mask_file = self.mask_dir / f'{name}{self.mask_suffix}.TIF'
        satellite_file = self.satellite_dir / f'{name}.TIF'
        art_name = random.choice(self.art_ids)
        art_file = self.art_dir / f'{art_name}.jpg'
        satellite = load_image(satellite_file)
        mask = load_image(mask_file)
        art = load_image(art_file)
        assert satellite.size == mask.size
        satellite = preprocess(satellite, self.scale, is_mask=False)
        mask = preprocess(mask, self.scale, is_mask=True)
        art = preprocess(art, self.scale, is_mask=False)
        mapped = np.zeros_like(mask, dtype=np.int64)
        for v in np.unique(mask):
            v = int(v)
            l2 = 0 if v == 0 else L3_INDEX_TO_L2_CODE.get(v, 0)
            ci = self.l2_to_idx.get(l2, 0)
            mapped[mask == v] = ci
        return {
            'image': torch.as_tensor(satellite.copy()).float().contiguous(),
            'art': torch.as_tensor(art.copy()).float().contiguous(),
            'mask': torch.as_tensor(mapped.copy()).long().contiguous()
        }


class UnifiedDatasetL2:
    @staticmethod
    def create_dataset(model_type, satellite_dir, mask_dir, art_dir=None, scale=1, mask_suffix='', l2_order=None, validate_masks=True):
        """validate_masks=True: 픽셀값이 0 또는 L3 인덱스(1~33)인 마스크만 학습에 포함(문제 없는 데이터만 사용)."""
        l2_order = l2_order or get_l2_order()
        if model_type == 'unet':
            return BasicDatasetL2(satellite_dir, mask_dir, scale, mask_suffix, l2_order, validate_masks=validate_masks)
        if model_type == 'unet-adaptive':
            if art_dir is None:
                raise ValueError('art_dir required for unet-adaptive')
            return StyleTransferDatasetL2(satellite_dir, mask_dir, art_dir, scale, mask_suffix, l2_order, validate_masks=validate_masks)
        raise ValueError(f'Unknown model_type: {model_type}')
