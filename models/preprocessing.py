import random

from .inferencer import (
    Remover
)

from PIL import (
    Image
)

from torchvision.transforms import (
    Compose, 
    ToTensor, 
    Resize,
    RandomVerticalFlip,
    RandomHorizontalFlip,
    RandomAutocontrast,
    ToPILImage,
    ColorJitter
)

class Annotation:
    def __init__(self, cls_idx, x1, y1, x2, y2):
        self.X1 = x1
        self.X2 = x2
        self.Y1 = y1
        self.Y2 = y2
        self.ID = cls_idx

class MarkObject:
    def __init__(self, img, label_store):
        '''
        label_store is a list of marks in object:
        label_store = [
            [anno11, anno12, ...], # mark C
            [anno21, anno22, ...], # mark A
            [anno31, anno32, ...], # mark S
            [anno41, anno42, ...]  # mark P
        ]
        '''
        self.label_store = label_store
        self.image = img

class ClassImbalanceSolver:
    def __init__(self):
        self.remover = Remover()

    def solve(self, mark_obj : MarkObject, rmv_idx : int):
        '''
        mark_obj (MarkObject), rmv_idx (int) : index of class want to remove
        --------
        return : 3 images
        '''
        # remove a random annotation of rmv_idx
        _rmv_pil = self._remove_random(mark_obj.image, mark_obj.label_store[rmv_idx])
        # create random 1 : augmentation 1
        _rmv_pil_aug_1 = self._create_random_sample_1(_rmv_pil)
        # create random 2 : augmentation 2
        _rmv_pil_aug_2 = self._create_random_sample_2(_rmv_pil)

        return _rmv_pil, _rmv_pil_aug_1, _rmv_pil_aug_2

    def solve(self, pil : Image, x1 : float, y1 : float, x2 : float, y2 : float):
        # remove annotation
        _rmv_pil = self._remove(pil, rect=[x1, y1, x2, y2, (x2, y2)], padding=10)
        # create random 1 : augmentation 1
        _rmv_pil_aug_1 = self._create_random_sample_1(_rmv_pil)
        # create random 2 : augmentation 2
        _rmv_pil_aug_2 = self._create_random_sample_2(_rmv_pil)

        return _rmv_pil, _rmv_pil_aug_1, _rmv_pil_aug_2

    #
    #
    def _remove(self, pil_img, rect, padding=10):
        _rmv_pil = self.remover.remove(pil_img, rect, padding)
        return _rmv_pil

    def _remove_random(self, pil_img, label_list):
        '''
        Remove random label in label_list from pil_img
        '''
        _rmv_obj = random.choice(label_list)
        _rmv_rect = [_rmv_obj.X1, _rmv_obj.Y1, _rmv_obj.X2, _rmv_obj.Y2, (_rmv_obj.X2, _rmv_obj.Y2)]
        _rmv_pil = self.remover.remove(pil_img, _rmv_rect)
        return _rmv_pil
    
    def _create_random_sample_1(self, rmv_pil):
        _rmv_pil = rmv_pil.copy()
        _transforms = Compose([
            RandomHorizontalFlip(),
            RandomAutocontrast(),
            ColorJitter(brightness=(0.6, 0.9))
        ])
        _transformed_pil = _transforms(_rmv_pil)
        return _transformed_pil
    
    def _create_random_sample_2(self, rmv_pil):
        _rmv_pil = rmv_pil.copy()
        _transforms = Compose([
            RandomVerticalFlip(),
            RandomAutocontrast(),
            ColorJitter(brightness=(1.1, 1.5))
        ])
        _transformed_pil = _transforms(_rmv_pil)
        return _transformed_pil
