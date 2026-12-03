import os
import torch
import mlflow
import requests

from argparse import (
    ArgumentParser
)

from ultralytics import (
    YOLO,
    RTDETR,
    settings
)

from mlflow import (
    MlflowClient
)


parser = ArgumentParser(description='Ultralytics Trainer Hyperparameters Parser')

parser.add_argument('--model', type=str, default="yolov9c",
                    help='choose an ultralytics model to work with')
parser.add_argument('--data', type=str, default="./models/trainer/datasets/00001/dataset_2/data.yaml",
                    help="the location of dataset configuration (yaml file)")
parser.add_argument('--epochs', type=int, default=10,
                    help='the number of epochs')
parser.add_argument('--imgsz', type=int, default=640,
                    help='the image size')
parser.add_argument('--workers', type=int, default=1,
                    help='the number of data loading threads')
parser.add_argument('--bs', type=int, default=16,
                    help='the size of batch (batch size)')
### Parameters for logging MLFlow
parser.add_argument('--exp-key', type=str, default='region',
                    help='the experiment type, we supply 2 keys, include: region, marks')
parser.add_argument('--host', type=str, default='127.0.0.1',
                    help='the mlflow server ip address')
parser.add_argument('--port', type=str, default='8080',
                    help='the mlflow server port')


def setting_mlflow(args):

    os.makedirs(r'runs/mlflow', exist_ok=True)

    server_uri = f'http://{args.host}:{args.port}'

    mlflow.set_tracking_uri(server_uri)

    support_exps = {
        'region' : {
            'name' : 'Ultralytics-Models-Region',
            'tags' : {
                'project_name' : 'region-detection',
                'store_dept' : 'produce',
                'project_quarter' : 'Q1,Q2-2024',
                'mlflow.note.content' : (
                    "This is a object detection project, target on Region (Cell, Connector, Jig). "
                    "This experiment contains the produce model for ultralytics productions, include : YOLOv9c, YOLOv9e, YOLOv8m, RT-DETR"
                )
            }
        },
        'marks'  : {
            'name' : 'Ultralytics-Models-Marks',
            'tags' : {
                'project_name' : 'marks-detection',
                'store_dept' : 'produce',
                'project_quarter' : 'Q1,Q2-2024',
                'mlflow.note.content' : (
                    "This is a object detection project, target on Marks (Mark A, Mark C, Mark S, Mark P). "
                    "This experiment contains the produce model for ultralytics productions, include : YOLOv9c, YOLOv9e, YOLOv8m, RT-DETR"
                )
            }
        }
    }

    client = MlflowClient(tracking_uri=server_uri)

    if (client.get_experiment_by_name(name=support_exps[args.exp_key]['name']) == None):
        client.create_experiment(
            name=support_exps[args.exp_key]['name'],
            tags=support_exps[args.exp_key]['tags']
            )

    os.environ['MLFLOW_EXPERIMENT_NAME'] = support_exps[args.exp_key]['name']
    os.environ['MLFLOW_RUN_NAME'] = args.model
    os.environ['MLFLOW_TRACKING_URI'] = server_uri

def setting_mlflow_artifact_(model, model_name):
    mlflow.pytorch.log_model(model, model_name)

def check_mlflow_serving(server_url):
    try:
        # Gửi một yêu cầu HTTP GET đến endpoint `/ping` hoặc `/health`
        response = requests.get(f"{server_url}/health")
        
        if response.status_code == 200:
            return True
        else:
            return False
    except requests.ConnectionError:
        return False

if __name__ == '__main__':
    # Args parser
    args = parser.parse_args()

    # Device checker
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Current process is running on : {device}')

    # Detect model : we do experiment with 4 models
    support_models = {
        'yolov9c' : 'yolov9c.pt',
        'yolov9e' : 'yolov9e.pt',
        'yolov8m' : 'yolov8m.pt',
        'rtdetr' : 'rtdetr-l.pt',
        # We can extend support models by defind them here
    }   

    pretrained_dir = os.path.join('models', 'trainer', 'pretrained')

    if check_mlflow_serving(f'http://{args.host}:{args.port}') == False:
        raise Exception(f'MLFlow server is going serving on {f'runs-{args.exp_key}/detect'}, but it is not running...')

    if args.model in support_models == False:
        raise ValueError(f'You had chosen an unsupported model (001) : {args.model} | supported models : {support_models.keys()}')
    
    if 'yolo' in args.model:
        net = YOLO(
            model=os.path.join(pretrained_dir, support_models[args.model])
            ).to(device)
    elif 'rtdetr' in args.model:
        net = RTDETR(
            model=os.path.join(pretrained_dir, support_models[args.model])
            ).to(device)
    else:
        raise ValueError(f'You had chosen an unsupported model (002) : {args.model} | supported models : {support_models.keys()}')

    # Setting MLFlow
    setting_mlflow(args)
    settings.update({'mlflow': True})

    # Train
    net.info()
    net.train(
        data=args.data, 
        epochs=args.epochs, 
        batch=args.bs, 
        workers=args.workers, 
        imgsz=args.imgsz, 
        name=args.model,
        project=f'runs-{args.exp_key}/detect'
        )

    # Setting MLFlow
    settings.update({'mlflow': False})
    settings.reset()