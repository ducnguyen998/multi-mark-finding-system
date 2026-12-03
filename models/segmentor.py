import torch
import numpy as np

from PIL import (
    Image
)

from ultralytics import (
    SAM, YOLO, FastSAM
)

from ultralytics.models.fastsam import (
    FastSAMPredictor
)

from .u2net.module import (
    U2NETModule
)

from config.base import (
    ModelDirectory,
    SampleDirectory
)

from models.define import (
    ESegModel
)

from ultralytics.engine.results import (
    Masks
)
from torch.nn import (
    functional as F
)

#

class Segmentor:
    
    def __init__(self) -> None:
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        print(f'Create models, running on : {device} ...')
        
        self.m_sam_2_0_b = SAM (model=ModelDirectory.DIR_SAM_2_0_B).to(device)
        self.m_sam_2_0_s = SAM (model=ModelDirectory.DIR_SAM_2_0_S).to(device)
        self.m_sam_2_1_b = SAM (model=ModelDirectory.DIR_SAM_2_1_B).to(device)
        self.m_sam_2_1_s = SAM (model=ModelDirectory.DIR_SAM_2_1_S).to(device)
        self.m_yolo_11_m = YOLO(model=ModelDirectory.DIR_YOLO_11_M).to(device)
        self.m_yolo_11_s = YOLO(model=ModelDirectory.DIR_YOLO_11_S).to(device)
        self.m_fst_sam_x = FastSAMPredictor(overrides=dict(conf=0.25, task='segment', mode='predict', model=ModelDirectory.DIR_FST_SAM_X, save=False, imgsz=1024))
        self.m_fst_sam_s = FastSAMPredictor(overrides=dict(conf=0.25, task='segment', mode='predict', model=ModelDirectory.DIR_FST_SAM_S, save=False, imgsz=1024))
        self.m_u_2_net_n = U2NETModule(model_dir=ModelDirectory.DIR_U_2_NET_N)
        self.m_u_2_net_p = U2NETModule(model_dir=ModelDirectory.DIR_U_2_NET_P)
        
        print(f'Initialize models ...')
        
        self.__do_sample__()
        
    def __do_sample__(self):
        _r01 = self.m_sam_2_0_b(
            SampleDirectory.DIR_SAMPLE, bboxes=(0,0,10,10)
        )
        _r02 = self.m_sam_2_0_s(
            SampleDirectory.DIR_SAMPLE, bboxes=(0,0,10,10)
        )
        _r03 = self.m_sam_2_1_b(
            SampleDirectory.DIR_SAMPLE, bboxes=(0,0,10,10)
        )
        _r04 = self.m_sam_2_1_s(
            SampleDirectory.DIR_SAMPLE, bboxes=(0,0,10,10)
        )
        _r05 = self.m_yolo_11_m(
            SampleDirectory.DIR_SAMPLE
        )
        _r06 = self.m_yolo_11_s(
            SampleDirectory.DIR_SAMPLE
        )
        _r07 = self.m_fst_sam_x(
            SampleDirectory.DIR_SAMPLE
        )
        _r08 = self.m_fst_sam_s(
            SampleDirectory.DIR_SAMPLE
        )
        #_r09 = self.m_u_2_net_n(
        #    SampleDirectory.DIR_SAMPLE
        #)
        #_r10 = self.m_u_2_net_p(
        #    SampleDirectory.DIR_SAMPLE
        #)
        
    async def segment(self, image : Image, region, esegmodel):
        print(f'Prepare segment by : {esegmodel}')
        
        cropped = image.crop(region)
        
        if esegmodel == ESegModel.SAM_2_0_B:
            bboxes = (0,0,cropped.size[0],cropped.size[1])
            results = self.m_sam_2_0_b(cropped, bboxes=bboxes)
            #return results
        elif esegmodel == ESegModel.SAM_2_0_S:
            bboxes = (0,0,cropped.size[0],cropped.size[1])
            results = self.m_sam_2_0_s(cropped, bboxes=bboxes)
            #return results
        elif esegmodel == ESegModel.SAM_2_1_B:
            bboxes = (0,0,cropped.size[0],cropped.size[1])
            results = self.m_sam_2_1_b(cropped, bboxes=bboxes)
            #return results
        elif esegmodel == ESegModel.SAM_2_1_S:
            bboxes = (0,0,cropped.size[0],cropped.size[1])
            results = self.m_sam_2_1_s(cropped, bboxes=bboxes)
            #return results
        elif esegmodel == ESegModel.FST_SAM_X:
            results = self.m_fst_sam_x(cropped)
        elif esegmodel == ESegModel.FST_SAM_S:
            results = self.m_fst_sam_s(cropped)
            
        elif esegmodel == ESegModel.YOLO_11_M:
            results = self.m_yolo_11_m(cropped)     
        elif esegmodel == ESegModel.YOLO_11_S:
            results = self.m_yolo_11_s(cropped)
        elif esegmodel == ESegModel.U_2_NET_N:
            results = self.m_u_2_net_n(cropped)
        elif esegmodel == ESegModel.U_2_NET_P:
            results = self.m_u_2_net_p(cropped)
        else:
            return None
        
        if True: # esegmodel == ESegModel.YOLO_11_M or esegmodel == ESegModel.YOLO_11_S or esegmodel == ESegModel.U_2_NET_N or esegmodel == ESegModel.U_2_NET_P:       
            (w, h) = image.size
            
            original_masks = results[0].masks
            
            (x, y, X, Y) = region
            
            if original_masks.data.dtype == torch.bool:
                            
                results[0].masks = Masks(
                    masks=~original_masks.data,
                    orig_shape=(h,w),  # (H, W) 
                )
                  
                out_mask = torch.zeros(1,h,w)
                out_mask[:,y:Y,x:X] = F.interpolate(results[0].masks.data.byte().unsqueeze(0), size=original_masks.orig_shape, mode='nearest-exact')
            else:
                out_mask = torch.zeros(1,h,w)
                out_mask[:,y:Y,x:X] = F.interpolate(original_masks.data.unsqueeze(0), size=original_masks.orig_shape, mode='nearest-exact')
             
            new_masks = Masks(
                masks=out_mask,
                orig_shape=(h,w),  # (H, W) 
            )

            # Process results
            for r in results:
                masks = r.masks  # Masks object for segmentation masks outputs
                boxes = r.boxes  # Boxes object for bounding box outputs
                probs = r.probs  # Class probabilities for classification outputs
                # iterate masks
                if masks is not None:
                    for mask in masks.xy: # getting the mask coordinates.
                        print(mask)
                if boxes is not None:
                    for box in boxes.xyxy: # getting the box coordinates.
                        print(box)
                if probs is not None:
                    print(probs)

                # Save the segmented image with masks overlaid.
                im_array = r.plot()  # plot a BGR numpy array of predictions
                from PIL import Image
                import numpy as np
                im = Image.fromarray(im_array[..., ::-1])  # RGB PIL image
                im.show()  # show image
                #im.save('results.jpg')  # save image
            
            results[0].masks = new_masks     
            
        return results
    
    async def segment_by_prompts(self, image : Image, bboxes, points, labels, esegmodel):
        if esegmodel != ESegModel.SAM_2_0_B \
            and esegmodel != ESegModel.SAM_2_0_S \
            and esegmodel != ESegModel.SAM_2_1_B \
            and esegmodel != ESegModel.SAM_2_1_S:
            return None
        else:          
            print(f'Prepare segment by : {esegmodel} | and prompts : {points},{labels}')  
                         
            if esegmodel == ESegModel.SAM_2_0_B:
                results = self.m_sam_2_0_b(image, points=points, labels=labels)
                #return results
            elif esegmodel == ESegModel.SAM_2_0_S:
                results = self.m_sam_2_0_s(image, points=points, labels=labels)
                #return results
            elif esegmodel == ESegModel.SAM_2_1_B:
                results = self.m_sam_2_1_b(image, points=points, labels=labels)
                #return results
            elif esegmodel == ESegModel.SAM_2_1_S:
                results = self.m_sam_2_1_s(image, points=points, labels=labels)
            else:
                results = None
                
            # Process results
            for r in results:
                masks = r.masks  # Masks object for segmentation masks outputs
                boxes = r.boxes  # Boxes object for bounding box outputs
                probs = r.probs  # Class probabilities for classification outputs
                # iterate masks
                if masks is not None:
                    for mask in masks.xy: # getting the mask coordinates.
                        print(mask)
                if boxes is not None:
                    for box in boxes.xyxy: # getting the box coordinates.
                        print(box)
                if probs is not None:
                    print(probs)

                # Save the segmented image with masks overlaid.
                im_array = r.plot()  # plot a BGR numpy array of predictions
                from PIL import Image
                import numpy as np
                im = Image.fromarray(im_array[..., ::-1])  # RGB PIL image
                im.show()  # show image
                #im.save('results.jpg')  # save image
                
            return results