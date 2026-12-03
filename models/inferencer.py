import json
import torch

from PIL import (
    Image
)

from ultralytics import (
    YOLO,
    RTDETR
)

from config.base import (
    ModelDirectory,
    SampleDirectory
)

from models.define import (
    EModel,
    ERegion,
    ESequence,
    Enum
)

#
from tools.utils.base import (
    ObjectRemove
)

from tools.utils.deepFill import (
    Generator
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

#

class Detector:
    #
    def __init__(self) -> None:

        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        print(f'Create models, running on : {device} ...')

        #
        self.m_detr = \
            RTDETR(
            model=ModelDirectory.DIR_RTDETR
            ).to(device)
        self.m_yolo = \
            YOLO(
            model=ModelDirectory.DIR_YOLOV9
            ).to(device)
        self.m_detr_mark = \
            RTDETR(
            model=ModelDirectory.DIR_RTDETR_MARK
            ).to(device)
        self.m_yolo_mark = \
            YOLO(
            model=ModelDirectory.DIR_YOLOV9_MARK
            ).to(device)
        #

        print(f'Initialize models...')
        
        self.__do_sample__()

    #    
    def __do_sample__(self):
        _r1 = self.m_detr(
            SampleDirectory.DIR_SAMPLE
            )
        _r2 = self.m_yolo(
            SampleDirectory.DIR_SAMPLE
            )
        _r3 = self.m_detr_mark(
            SampleDirectory.DIR_SAMPLE
            )
        _r4 = self.m_yolo_mark(
            SampleDirectory.DIR_SAMPLE
            )
        
    #
    # Detect region only
    #
    async def detect(self, image, emodel):
        print(f'Prepare detect REGION by : {emodel}')
        if emodel == EModel.RTDETR:
            return self.m_detr(image)#[0].tojson()
        elif emodel == EModel.YOLOV9:
            return self.m_yolo(image)#[0].tojson()
        else:
            return None
    
    #
    # Detect marks by sequence 1
    #
    async def detect_seq_1(self, image, emodel, eregion):
        
        results = await self.detect(image, emodel)

        if eregion == ERegion.P1:
            clss = 'Cell'
        elif eregion == ERegion.P2:
            clss = 'Connector'
        elif eregion == ERegion.P3:
            clss = 'Jig'

        if results is not None:
            names = results[0].names
            connector_boxes = [box for box in results[0].boxes if names[box.cls.item()]==clss]

            if len(connector_boxes) == 0:
                return None

            max_conf_box = max(connector_boxes, key=lambda x: x.conf.item())

            # Get the connector region
            image = Image.fromarray(results[0].orig_img)
            xyxy = max_conf_box.xyxy[0]
            x_min = min(xyxy[0], xyxy[2]).item()
            x_max = max(xyxy[0], xyxy[2]).item()
            y_min = min(xyxy[1], xyxy[3]).item()
            y_max = max(xyxy[1], xyxy[3]).item()

            connector = image.crop((x_min, y_min, x_max, y_max))

            # Detect marks
            marks = await self.detect_seq_2(connector, emodel)

            data = marks[0].boxes.data.cpu().tolist()
            for i, row in enumerate(data):
                row[0] += x_min
                row[1] += y_min
                row[2] += x_min
                row[3] += y_min

            marks[0].boxes.data = torch.tensor(data)

            return marks
    
    #
    # Detect marks by sequence 2
    #
    async def detect_seq_2(self, image, emodel):
        print(f'Prepare detect MARKS by : {emodel}')
        if emodel == EModel.RTDETR:
            return self.m_detr_mark(image)#[0].tojson()
        elif emodel == EModel.YOLOV9:
            return self.m_yolo_mark(image)#[0].tojson()
        else:
            return None
        

class Remover:
    #
    def __init__(self) -> None:
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        print(f'Create models, running on : {device} ...')
        
        #
        self.transforms = Compose([
                Resize(320),
                ToTensor()
                ])
        self.deepfill = Generator(checkpoint=r"tools/assests/states_pt_places2.pth", return_flow=True)

    def remove(self, pil_image, rect, padding=10):
        rmv_pil = pil_image.copy()
        model = ObjectRemove(
                transforms=self.transforms, 
                inpaintModel=self.deepfill, 
                image=rmv_pil
                )
        rmv_img = model.remove(rect, padding=padding)
        rmv_pil = ToPILImage()(rmv_img)
        return rmv_pil
    
    def remove_mask(self, pil_image, mask):
        rmv_pil = pil_image.copy()
        model = ObjectRemove(
                transforms=self.transforms, 
                inpaintModel=self.deepfill, 
                image=rmv_pil
                )
        rmv_img = model.remove_mask(mask)
        rmv_pil = ToPILImage()(rmv_img)
        return rmv_pil
    
    def remove_list(self, pil_image, rects):
        rmv_pil = pil_image.clone()
        for rect in rects:
            model = ObjectRemove(
                transforms=self.transforms, 
                inpaintModel=self.deepfill, 
                image=rmv_pil
                )
            rmv_img = model.remove(rect)
            rmv_pil = ToPILImage()(rmv_img)
        return rmv_pil
    
    