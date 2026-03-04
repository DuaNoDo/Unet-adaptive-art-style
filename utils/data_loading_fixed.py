# 데이터 로딩 모듈

import logging
import numpy as np
import torch
from PIL import Image
from functools import lru_cache
from functools import partial
from itertools import repeat
from multiprocessing import Pool
from os import listdir
from os.path import splitext, isfile, join
from pathlib import Path
from torch.utils.data import Dataset
from tqdm import tqdm
import random
import cv2

try:
    from osgeo import gdal
    GDAL_AVAILABLE = True
except ImportError:
    GDAL_AVAILABLE = False
    print("Warning: GDAL is not available. TIFF files will be loaded with PIL instead.")


def load_image(filename):
    ext = splitext(filename)[1].lower()
    
    if ext in ['.tif', '.tiff', '.TIF', '.TIFF']:
        img_array = cv2.imread(str(filename), cv2.IMREAD_UNCHANGED)
        if img_array is None:
            return Image.open(filename)
        
        if len(img_array.shape) == 3 and img_array.shape[2] == 4:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_BGRA2RGBA)
        elif len(img_array.shape) == 3 and img_array.shape[2] == 3:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)
        
        return Image.fromarray(img_array)
    elif ext == '.npy':
        return Image.fromarray(np.load(filename))
    elif ext in ['.pt', '.pth']:
        return Image.fromarray(torch.load(filename).numpy())
    else:
        return Image.open(filename)


def load_tiff_with_gdal(filename):
    if not isinstance(filename, str):
        filename = str(filename)
    
    dataset = gdal.Open(filename)
    if dataset is None:
        return Image.open(filename)
    
    num_bands = dataset.RasterCount
    bands = []
    for i in range(1, min(num_bands + 1, 4)):
        band = dataset.GetRasterBand(i)
        band_array = band.ReadAsArray()
        if band_array is None:
            return Image.open(filename)
        bands.append(band_array)
    
    if len(bands) == 1:
        img_array = bands[0]
    elif len(bands) == 2:
        img_array = np.stack([bands[0], bands[1], bands[0]], axis=2)
    else:
        img_array = np.stack(bands[:3], axis=2)
    
    if img_array.dtype in [np.uint16, np.uint32, np.float32, np.float64]:
        if img_array.max() > 255:
            img_array = (img_array / img_array.max() * 255).astype(np.uint8)
        else:
            img_array = img_array.astype(np.uint8)
    
    return Image.fromarray(img_array)


class BasicDataset(Dataset):
    def __init__(self, images_dir, masks_dir, scale=1, mask_suffix=''):
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        assert 0 < scale <= 1, 'Scale must be between 0 and 1'
        self.scale = scale
        self.mask_suffix = mask_suffix

        satellite_files = list(self.images_dir.glob('*.TIF'))
        self.satellite_ids = [f.stem for f in sorted(satellite_files)]
        
        mask_files = list(self.masks_dir.glob('*.TIF'))
        self.mask_ids = [f.stem for f in sorted(mask_files)]
        
        self.satellite_ids = [id for id in self.satellite_ids if id in self.mask_ids]
        self.ids = self.satellite_ids
        if not self.satellite_ids:
            raise RuntimeError(f'No input file found in {images_dir}, make sure you put your images there')

        logging.info(f'Creating dataset with {len(self.satellite_ids)} examples')
        logging.info('Scanning mask files to determine unique values')
        self.mask_values = self._scan_mask_values()
        logging.info(f'Found unique mask values: {self.mask_values}')
        self.value_mapping = {val: idx for idx, val in enumerate(sorted(self.mask_values))}
        logging.info(f'Mask value mapping: {dict(list(self.value_mapping.items())[:5])}...')

    def _scan_mask_values(self):
        mask_values = set()
        for name in tqdm(self.satellite_ids, desc='Scanning masks'):
            mask_file = self.masks_dir / f'{name}{self.mask_suffix}.TIF'
            if mask_file.exists():
                try:
                    mask = load_image(mask_file)
                    mask_array = np.array(mask)
                    unique_vals = np.unique(mask_array)
                    mask_values.update(unique_vals)
                except Exception as e:
                    logging.warning(f'Error scanning mask {mask_file}: {e}')
        
        return sorted(list(mask_values))

    def __len__(self):
        return len(self.satellite_ids)

    @staticmethod
    def preprocess(mask_values, pil_img, scale, is_mask):
        w, h = pil_img.size
        newW, newH = int(scale * w), int(scale * h)
        assert newW > 0 and newH > 0, 'Scale is too small, resized images would have no pixel'
        pil_img = pil_img.resize((newW, newH), resample=Image.NEAREST if is_mask else Image.BICUBIC)
        img_ndarray = np.asarray(pil_img)

        if img_ndarray.ndim == 2 and not is_mask:
            img_ndarray = img_ndarray[np.newaxis, ...]
        elif not is_mask:
            img_ndarray = img_ndarray.transpose((2, 0, 1))

        if not is_mask:
            img_ndarray = img_ndarray / 255

        return img_ndarray

    def __getitem__(self, idx):
        name = self.satellite_ids[idx]
        mask_file = self.masks_dir / f'{name}{self.mask_suffix}.TIF'
        img_file = self.images_dir / f'{name}.TIF'

        assert img_file.exists(), f'Image file not found: {img_file}'
        assert mask_file.exists(), f'Mask file not found: {mask_file}'

        mask = load_image(mask_file)
        img = load_image(img_file)

        assert img.size == mask.size, \
            f'Image and mask {name} should be the same size, but are {img.size} and {mask.size}'

        img = self.preprocess(self.mask_values, img, self.scale, is_mask=False)
        mask = self.preprocess(self.mask_values, mask, self.scale, is_mask=True)

        # 마스크 값 매핑: 1~33을 0~32로 매핑
        mapped_mask = np.zeros_like(mask)
        for original_val, mapped_val in self.value_mapping.items():
            mapped_mask[mask == original_val] = mapped_val

        return {
            'image': torch.as_tensor(img.copy()).float().contiguous(),
            'mask': torch.as_tensor(mapped_mask.copy()).long().contiguous()
        }


class StyleTransferDataset(Dataset):
    def __init__(self, satellite_dir, mask_dir, art_dir, scale=1, mask_suffix=''):
        self.satellite_dir = Path(satellite_dir)
        self.mask_dir = Path(mask_dir)
        self.art_dir = Path(art_dir)
        self.scale = scale
        self.mask_suffix = mask_suffix

        satellite_files = list(self.satellite_dir.glob('*.TIF'))
        self.satellite_ids = [f.stem for f in sorted(satellite_files)]
        
        mask_files = list(self.mask_dir.glob('*.TIF'))
        self.mask_ids = [f.stem for f in sorted(mask_files)]
        
        self.satellite_ids = [id for id in self.satellite_ids if id in self.mask_ids]
        art_files = list(self.art_dir.glob('*.jpg'))
        self.art_ids = [f.stem for f in sorted(art_files)]
        
        logging.info(f'Found {len(self.satellite_ids)} satellite images with masks')
        logging.info(f'Found {len(self.art_ids)} art images for style reference')
        logging.info('Scanning mask files to determine unique values')
        self.mask_values = self._scan_mask_values()
        logging.info(f'Found unique mask values: {self.mask_values}')
        self.value_mapping = {val: idx for idx, val in enumerate(sorted(self.mask_values))}
        logging.info(f'Mask value mapping: {dict(list(self.value_mapping.items())[:5])}...')

    def _scan_mask_values(self):
        mask_values = set()
        for name in tqdm(self.satellite_ids, desc='Scanning masks'):
            mask_file = self.mask_dir / f'{name}{self.mask_suffix}.TIF'
            if mask_file.exists():
                try:
                    mask = load_image(mask_file)
                    mask_array = np.array(mask)
                    unique_vals = np.unique(mask_array)
                    mask_values.update(unique_vals)
                except Exception as e:
                    logging.warning(f'Error scanning mask {mask_file}: {e}')
        
        return sorted(list(mask_values))

    def __len__(self):
        return len(self.satellite_ids)

    @staticmethod
    def preprocess(mask_values, pil_img, scale, is_mask):
        w, h = pil_img.size
        newW, newH = int(scale * w), int(scale * h)
        assert newW > 0 and newH > 0, 'Scale is too small, resized images would have no pixel'
        pil_img = pil_img.resize((newW, newH), resample=Image.NEAREST if is_mask else Image.BICUBIC)
        img_ndarray = np.asarray(pil_img)

        if img_ndarray.ndim == 2 and not is_mask:
            img_ndarray = img_ndarray[np.newaxis, ...]
        elif not is_mask:
            img_ndarray = img_ndarray.transpose((2, 0, 1))

        if not is_mask:
            img_ndarray = img_ndarray / 255

        return img_ndarray

    def __getitem__(self, idx):
        name = self.satellite_ids[idx]
        mask_file = self.mask_dir / f'{name}{self.mask_suffix}.TIF'
        satellite_file = self.satellite_dir / f'{name}.TIF'
        
        art_name = random.choice(self.art_ids)
        art_file = self.art_dir / f'{art_name}.jpg'

        assert satellite_file.exists(), f'Satellite file not found: {satellite_file}'
        assert mask_file.exists(), f'Mask file not found: {mask_file}'
        assert art_file.exists(), f'Art file not found: {art_file}'

        satellite = load_image(satellite_file)
        mask = load_image(mask_file)
        art = load_image(art_file)

        assert satellite.size == mask.size, \
            f'Satellite and mask {name} should be the same size, but are {satellite.size} and {mask.size}'

        satellite = self.preprocess(self.mask_values, satellite, self.scale, is_mask=False)
        mask = self.preprocess(self.mask_values, mask, self.scale, is_mask=True)
        art = self.preprocess(self.mask_values, art, self.scale, is_mask=False)
        if satellite.shape[0] != 4:
            raise ValueError(f"Satellite image should have 4 channels, but got {satellite.shape[0]} channels")
        
        if art.shape[0] != 3:
            raise ValueError(f"Art image should have 3 channels, but got {art.shape[0]} channels")
        mapped = np.zeros_like(mask)
        for orig, mapped_val in self.value_mapping.items():
            mapped[mask == orig] = mapped_val

        return {
            'image': torch.as_tensor(satellite.copy()).float().contiguous(),
            'art': torch.as_tensor(art.copy()).float().contiguous(),
            'mask': torch.as_tensor(mapped.copy()).long().contiguous()
        }


class UnifiedDataset:
    @staticmethod
    def create_dataset(model_type, satellite_dir, mask_dir, art_dir=None, scale=1, mask_suffix=''):
        if model_type == 'unet':
            return BasicDataset(satellite_dir, mask_dir, scale, mask_suffix)
        elif model_type == 'unet-adaptive':
            if art_dir is None:
                raise ValueError("art_dir is required for unet-adaptive model")
            return StyleTransferDataset(satellite_dir, mask_dir, art_dir, scale, mask_suffix)
        else:
            raise ValueError(f"Unknown model type: {model_type}. Supported types: 'unet', 'unet-adaptive'")


class CarvanaDataset(BasicDataset):
    pass
