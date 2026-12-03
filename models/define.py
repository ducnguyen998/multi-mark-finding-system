from enum import (
    Enum
)

class EModel(Enum):
    RTDETR = 0
    YOLOV9 = 1

class ESequence(Enum):
    SEQ0 = 0
    SEQ1 = 1
    SEQ2 = 2

class ERegion(Enum):
    P1 = 0
    P2 = 1
    P3 = 2

### Define for segmentation

class ESegModel(Enum):
    SAM_2_0_B = 0
    SAM_2_1_B = 1
    SAM_2_0_S = 2
    SAM_2_1_S = 3
    YOLO_11_M = 4
    YOLO_11_S = 5
    FST_SAM_X = 6
    FST_SAM_S = 7
    U_2_NET_N = 8
    U_2_NET_P = 9
    