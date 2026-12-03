# Multi-model Mark Finding System for Contact Alignment task

## Master AI Server Module

by **ducnguyen.998**

### Setup environments

Create a new virtual environment
`pip -m venv venv-master-server`

Active venv
`venv-master-server/Scripts/activate.bat`

Install dependencies
`pip install -r requirements.txt`

### How to run project ?

#### MANUAL

##### Run inference server

`python server.py`

##### Run tracking server

`mlflow server --backend-store-uri runs/mlflow --port 8080`

##### How to train a new model?

`python models/trainer/trainer_ultralytics.py --model yolov9c --epochs 100 --imgsz 480 --bs 16 --workers 12`

#### AUTOMATICS

##### Run inference server

`auto_start_server_ai.bat`

##### Run tracking server

`auto_start_server_tracking.bat`

##### How to train a new model?

`auto_train.bat`