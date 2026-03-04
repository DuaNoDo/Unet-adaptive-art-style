"""
커스텀 collate 함수 - 이미지 크기 통일
"""

import torch
import torch.nn.functional as F
from torch.utils.data.dataloader import default_collate


def custom_collate_fn(batch):
    """
    배치 내 이미지 크기를 통일하는 커스텀 collate 함수
    """
    if not batch:
        return batch
    
    # 첫 번째 샘플의 크기를 기준으로 설정
    first_sample = batch[0]
    if 'image' in first_sample:
        target_size = first_sample['image'].shape[-2:]  # (H, W)
    elif 'satellite' in first_sample:
        target_size = first_sample['satellite'].shape[-2:]  # (H, W)
    else:
        return default_collate(batch)
    
    # 모든 샘플의 이미지 크기를 통일
    processed_batch = []
    for sample in batch:
        processed_sample = {}
        
        for key, value in sample.items():
            if key in ['image', 'satellite', 'art'] and value.dim() == 3:  # (C, H, W)
                current_size = value.shape[-2:]
                if current_size != target_size:
                    # 크기가 다르면 리사이즈
                    processed_sample[key] = F.interpolate(
                        value.unsqueeze(0), 
                        size=target_size, 
                        mode='bicubic', 
                        align_corners=False
                    ).squeeze(0)
                else:
                    processed_sample[key] = value
            elif key == 'mask' and value.dim() == 2:  # (H, W)
                current_size = value.shape
                if current_size != target_size:
                    # 마스크는 nearest neighbor로 리사이즈
                    processed_sample[key] = F.interpolate(
                        value.unsqueeze(0).unsqueeze(0).float(), 
                        size=target_size, 
                        mode='nearest'
                    ).squeeze(0).squeeze(0).long()
                else:
                    processed_sample[key] = value
            else:
                processed_sample[key] = value
        
        processed_batch.append(processed_sample)
    
    return default_collate(processed_batch)
