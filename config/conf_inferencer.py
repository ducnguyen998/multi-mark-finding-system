from pathlib import(
    Path
)

class UltralyticsModelPath:
    def __init__(self, _p_mark, _p_region):
        self.MARKS  = Path(_p_mark)
        self.REGION = Path(_p_region)

# #######################################
# We currently integrate 2 models in our project : 
#
# - YOLOv9 (with yolov9c-pretrained)
#
# - RT-DETR (with rtdetr-l-pretrained)
# #######################################

MODEL = {
    'yolov9' : UltralyticsModelPath(
        _p_mark = 'yolov9c-marks.pt',
        _p_region = 'yolov9c.pt'
    ),
    'rtdetr' : UltralyticsModelPath(
        _p_mark = 'rtdetr-l-marks.pt',
        _p_region = 'rtdetr-l.pt'
    )
}

#
# Sample image for initialize networks
#
SAMPLE = Path('000.jpg')