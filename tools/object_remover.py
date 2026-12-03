import argparse
import matplotlib.pyplot as plt
import cv2
import os
import torch

from utils.base import (
    ObjectRemove
)

from utils.deepFill import (
    Generator
)

from torchvision.transforms import (
    Compose, 
    ToTensor, 
    Resize,
    RandomVerticalFlip,
    RandomHorizontalFlip,
    RandomAutocontrast,
    ToPILImage,
    ColorJitter
)

from PIL import (
    Image
)

deepfill_weights_path = r"tools\assests\states_pt_places2.pth" # Import deepfill weight path here

#########################
#create inpainting model#
#########################
deepfill = Generator(checkpoint=deepfill_weights_path, return_flow=True)

######################
transforms = Compose([
    Resize(320),
    ToTensor()
])

image_path = r'E:\PROJECTS\AI\ai-iva-b\dataset\raw.p2.marks\00001\00000.jpg'

######################
#create ObjectRemoval#
######################
model = ObjectRemove(transforms=transforms, 
                     inpaintModel=deepfill, 
                     image=Image.open(image_path))


output = model.remove() #model.run()

#################
#display results#
#################
img = cv2.cvtColor(model.image_orig[0].permute(1,2,0).numpy(),cv2.COLOR_RGB2BGR)
boxed = cv2.rectangle(img, (model.box[0], model.box[1]),(model.box[2], model.box[3]), (0,255,0),2)
boxed = cv2.cvtColor(boxed,cv2.COLOR_BGR2RGB)

##
## Augment
##
t1 = Compose([
    ToPILImage(),
    RandomHorizontalFlip(),
    RandomAutocontrast(),
    ColorJitter(brightness=(0.6, 0.9))
])

t2 = Compose([
    ToPILImage(),
    RandomVerticalFlip(),
    RandomAutocontrast(),
    ColorJitter(brightness=(1.1, 1.5))
])

fig,axs = plt.subplots(2,3,layout='constrained')
axs[0, 0].imshow(boxed)
axs[0, 0].set_title('Original Image Bounding Box')
axs[0, 1].imshow(model.image_masked.permute(1,2,0).detach().numpy())
axs[0, 1].set_title('Masked Image')
axs[0, 2].imshow(output)
axs[0, 2].set_title('Inpainted Image')
axs[1, 0].imshow(output)
axs[1, 0].set_title('Inpainted Image')
axs[1, 1].imshow(t1(output))
axs[1, 1].set_title('Random 1')
axs[1, 2].imshow(t2(output))
axs[1, 2].set_title('Random 2')
plt.show()
