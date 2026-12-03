from config import (
    conf_trainer,
    conf_model_supplier,
    conf_inferencer,
    conf_image_retriever
)

from pathlib import(
    Path
)

class ModelDirectory:
    ROOT = Path(__file__).parent.parent / Path('models') / Path('weights')
    # Region's model directory
    DIR_RTDETR = \
        ROOT / conf_inferencer.MODEL['rtdetr'].REGION
    DIR_YOLOV9 = \
        ROOT / conf_inferencer.MODEL['yolov9'].REGION
    # Marks's model directory
    DIR_RTDETR_MARK = \
        ROOT / conf_inferencer.MODEL['rtdetr'].MARKS
    DIR_YOLOV9_MARK = \
        ROOT / conf_inferencer.MODEL['yolov9'].MARKS

class LogerDirectory:
    ROOT = Path(__file__).parent.parent
    # Http log directory
    DIR_LOG = \
        ROOT / Path('logs')
    
class SampleDirectory:
    ROOT = Path(__file__).parent.parent / Path('models') / Path('assets')
    # Sample
    DIR_SAMPLE = \
        ROOT / conf_inferencer.SAMPLE
