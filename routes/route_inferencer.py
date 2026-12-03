import sys
import json
import os
import zipfile
import base64

from pathlib import (
    Path
)

sys.path.append(str(Path(__file__).parent))

from fastapi import (
    File,
    UploadFile,
    Response,
    Query
)

from fastapi import (
    APIRouter, 
    HTTPException
)

from fastapi.responses import (
    StreamingResponse
)

from models.inferencer import (
    Detector, 
    EModel,
    ESequence,
    ERegion
)

from models.preprocessing import (
    ClassImbalanceSolver
)

from PIL import (
    Image, ImageDraw
)

from io import (
    BytesIO
)

###

router = \
    APIRouter()

detector = \
    Detector()

imbalanceSolver = \
    ClassImbalanceSolver()

###

@router.post('/detect/{str_e_model}/{str_e_region}/{str_e_seq}')
async def detect(str_e_model, str_e_region, str_e_seq, file_upload : UploadFile = File (...)):

    try:
        mode = EModel[str_e_model]
        seq_ = ESequence[str_e_seq]
        roi_ = ERegion[str_e_region]
    except KeyError:
        raise HTTPException(status_code=404, detail="Invalidated request, key must be EModel type")

    image = Image.open(file_upload.file)

    if seq_ == ESequence.SEQ1:    
        response = await detector.detect_seq_1(image, mode, roi_)
    elif seq_ == ESequence.SEQ2:    
        response = await detector.detect_seq_2(image, mode)
    elif seq_ == ESequence.SEQ0:    
        response = await detector.detect(image, mode)
    else:
        response = [{'result' : 'invalid request'}]

    if (response == None):
        response = [{'result' : 'no object has been detected'}]

    if isinstance(response[0], dict):
        ret = None
    else:
        ret = response[0].tojson()

    print(ret)
    return Response(content=ret, media_type='application/json')


@router.post('/solver/rmv_pil')
async def solve(
    x1 : float = Query(description='X1'),
    y1 : float = Query(description='Y1'),
    x2 : float = Query(description='X2'),
    y2 : float = Query(description='Y2'),
    file_upload : UploadFile = File (...)
    ):
    
    image = Image.open(file_upload.file)
    images = imbalanceSolver.solve(image, x1, y1, x2, y2)

    #
    #zip_buffer = BytesIO()
    #
    #with zipfile.ZipFile(zip_buffer, 'a', zipfile.ZIP_DEFLATED, False) as zf:
    #    for i, img in enumerate(images):
    #        img_byte_arr = BytesIO()
    #        img.save(img_byte_arr, format='PNG')
    #        img_byte_arr.seek(0)
    #        zf.writestr(f'image_{i+1}.png', img_byte_arr.getvalue())
    #
    #zip_buffer.seek(0)
    #
    #return StreamingResponse(zip_buffer, media_type='application/zip', headers={
    #    "Content-Disposition" : "attachment; filename=images.zip"
    #})
    #

    def pil_to_base64(img):
        img_byte_arr = BytesIO()
        img.save(img_byte_arr, format='PNG')
        img_byte_arr.seek(0)
        return base64.b64encode(img_byte_arr.getvalue()).decode('utf-8')

    w, h = images[0].size
    draw = ImageDraw.Draw(images[0])
    draw.rectangle(((x1 * w, y1 * h), (x2 * w, y2 * h)), fill=None,  outline='lime')

    content_dict = {}

    content_dict['rmv_pil'] = pil_to_base64(images[0])
    content_dict['rmv_pil_aug_1'] = pil_to_base64(images[1])
    content_dict['rmv_pil_aug_2'] = pil_to_base64(images[2])

    return Response(content=json.dumps(content_dict), media_type="application/json")