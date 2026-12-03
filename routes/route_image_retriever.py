import sys
import json
import os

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

from PIL import (
    Image
)

###

router = \
    APIRouter()


@router.post('/upload/{str_eqp_id}/{str_filename}')
async def upload(str_eqp_id, str_filename, file_upload : UploadFile = File(...)):

    save_dir = Path(__file__).parent.parent / Path('uploads')

    os.makedirs(save_dir, exist_ok=True)

    save_pth = os.path.join(save_dir, f"{str_eqp_id}_{str_filename}")
    
    Image.open(file_upload.file).save(save_pth)

    return Response(content=None, media_type='application/json')

