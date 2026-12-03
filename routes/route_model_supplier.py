import sys
import json
import os
import time


from pathlib import (
    Path
)

sys.path.append(str(Path(__file__).parent))

from fastapi import (
    File,
    UploadFile,
    Response
)

from fastapi import (
    APIRouter, 
    HTTPException
)

from fastapi.responses import (
    FileResponse
)

from config.base import (
    ModelDirectory
)

###

router = \
    APIRouter()

###

def get_model_register():
    return {
        'rtdetr' : \
            os.path.getctime(ModelDirectory.DIR_RTDETR),
        'rtdetr-marks' : \
            os.path.getctime(ModelDirectory.DIR_RTDETR_MARK),
        'yolov9' : \
            os.path.getctime(ModelDirectory.DIR_YOLOV9),
        'yolov9-marks' : \
            os.path.getctime(ModelDirectory.DIR_YOLOV9_MARK)
    }

def is_new_update_released(model, model_register_current):
    if model in model_register == False:
        return False
    else:
        print(f'model_register[model]={model_register[model]},model_register_current[model]={model_register_current[model]} - {model_register[model] < model_register_current[model]}')
        return model_register[model] < model_register_current[model]

###

model_register = get_model_register()
#model_register_current = get_model_register() # call that when we want to notify a new update have been released

###

@router.post("/update/checker")
async def update_checker():

    model_register_current = get_model_register()

    update_flag = False

    for model in model_register:
        print(f'Checking in : {model}')
        update_flag |= is_new_update_released(model, model_register_current)

    if update_flag:
        print(f'There are some new models')

    return {"result": update_flag}

### Download models

@router.get("/download/{file_name}")
async def download_file(file_name: str):
    file_path = file_name #os.path.join("files", file_name)
    if os.path.exists(file_path):
        return FileResponse(file_path, media_type='application/octet-stream', filename=file_name)
    return {"error": "File not found"}
