"""
L2 코드 설정: Fixed 마스크(L3 인덱스) → L2 → 클래스 인덱스 1:1 (통합 없음).
GT/추론 가시화 시 동일 L2 순서 사용.
"""

# L3 인덱스(1~33) → L2 코드 (기존 프로젝트와 동일)
L3_CODES = [111, 112, 121, 131, 141, 153, 154, 155, 161, 162, 163, 222, 311, 331, 411, 423, 511, 622, 623, 711, 712, 231, 321, 422, 612, 132, 613, 221, 241, 251, 252, 151, 421]
L3_INDEX_TO_CODE = {i: code for i, code in enumerate(L3_CODES, 1)}
L3_INDEX_TO_L2_CODE = {idx: (l3_code // 10) for idx, l3_code in L3_INDEX_TO_CODE.items()}
L3_INDEX_TO_L2_CODE[0] = 0  # 배경

# L2_ORDER: 클래스 인덱스 i = L2_ORDER[i]. 데이터에 등장하는 L2 정렬 (통합 없음)
L2_ORDER = [0, 11, 12, 13, 14, 15, 16, 22, 23, 31, 32, 33, 41, 42, 51, 62, 71]

# 사용자 제공 L2 → RGB (가시화용, visualize_gt_masks_l2_colors와 동일)
L2_CODE_TO_RGB = {
    0: (193, 219, 236),
    11: (254, 230, 194),
    12: (192, 132, 132),
    13: (237, 131, 184),
    14: (246, 113, 138),
    15: (247, 65, 42),
    16: (246, 177, 18),
    22: (247, 249, 102),
    23: (223, 220, 115),
    24: (184, 177, 44),
    25: (184, 145, 18),
    31: (51, 160, 44),
    32: (10, 79, 64),
    33: (51, 102, 51),
    41: (161, 213, 148),
    42: (96, 126, 51),
    51: (180, 167, 208),
    61: (193, 219, 236),
    62: (159, 242, 255),
    71: (62, 167, 255),
}


def get_l2_order():
    return L2_ORDER.copy()


def l2_to_class_index(l2_code, l2_order=None):
    l2_order = l2_order or L2_ORDER
    if l2_code not in l2_order:
        return 0
    return l2_order.index(l2_code)


def class_index_to_l2(class_idx, l2_order=None):
    l2_order = l2_order or L2_ORDER
    if class_idx < 0 or class_idx >= len(l2_order):
        return 0
    return l2_order[class_idx]
