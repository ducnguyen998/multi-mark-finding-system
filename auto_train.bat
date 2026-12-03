REM Title setup
title Master AI (Ultralytics Trainer)

REM cd

e:

cd E:\PROJECTS\AI\ai-fast-api-master-server

REM Activate the virtual environment
call  E:\PROJECTS\VENV\venv-ai-server-fast-api\Scripts\activate_echo_off.bat

REM Run the Python script
python models\trainer\trainer_ultralytics.py --model yolov9c --data E:\PROJECTS\AI\ai-iva-b\dataset\raw.p2.marks\00001\dataset_2\data.yaml --workers 1 --bs 8 --imgsz 480 --epochs 4 --exp-key marks

timeout 999


