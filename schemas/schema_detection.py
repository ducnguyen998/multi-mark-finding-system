from pydantic import (
    BaseModel
)

class Box(BaseModel):
    x1 : float = 0.00
    x2 : float = 0.00
    y1 : float = 0.00
    y2 : float = 0.00

class UltralyticDetectionResponse(BaseModel):
    name : str = ''
    class_id : int = -1
    confidence : float = 0.00
    confidence : float = 0.00
    confidence : float = 0.00
    confidence : float = 0.00
    box : Box = None