import copy
import cv2
import numpy as np
import torch
import torchvision.transforms as T  

from torchvision.io import (
    read_image, 
    ImageReadMode
)

from PIL import (
    Image
)

#
# Remove an object by a region in an image
#
class ObjectRemove():

    def __init__(self, transforms = None, inpaintModel= None, image = None) -> None:
        self.inpaintModel = inpaintModel
        self.transforms = transforms
        self.image = image
        self.highest_prob_mask = None
        self.image_orig = None
        self.image_masked = None
        self.box = None

    def run(self):
        '''
        Main run program 
        '''
        #read in image and transform
        print('Reading in image')
        images = self.preprocess_image()
        self.image_orig = images

        print('user click')
        #user click
        ref_points = self.user_click()
        self.box = ref_points
        self.highest_prob_mask = self.find_mask(images[0], ref_points)
       
        self.highest_prob_mask[self.highest_prob_mask > 0.1] = 1
        self.highest_prob_mask[self.highest_prob_mask < 0.1] = 0
        self.image_masked = (images[0]*(1-self.highest_prob_mask))
        print('inpaint')
        #inpaint
        output = self.inpaint()
        
        #return final inpainted image
        return output

    #
    # rect : [x1,y1,x2,y2,(x2,y2)] % in ratio with w and h
    #
    def remove(self, rect=[0.41, 0.24, 0.57, 0.67, (0.57, 0.67)], padding=10):
        #read in image and transform
        print('Reading in image')
        images = self.preprocess_image()
        self.image_orig = images
        _, h, w = images[0].shape
        #do inpaint
        ref_points = [ 
            int(rect[0] * w) - padding, 
            int(rect[1] * h) - padding, 
            int(rect[2] * w) + padding, 
            int(rect[3] * h) + padding, 
            (
                int(rect[2] * w), 
                int(rect[3] * h)
            ) 
            ]
        self.box = ref_points
        self.highest_prob_mask = self.find_mask(images[0], ref_points)
       
        self.highest_prob_mask[self.highest_prob_mask > 0.1] = 1
        self.highest_prob_mask[self.highest_prob_mask < 0.1] = 0
        self.image_masked = (images[0]*(1-self.highest_prob_mask))
        print('inpaint')
        #inpaint
        output = self.inpaint()

        #return final inpainted image
        return output

    def find_mask(self, img, rectangle):
        '''
        Finds the mask with highest probability in the rectangle given   
        '''
        roi_mask = torch.zeros(img.shape)
        roi_mask[0, rectangle[1] : rectangle[3], rectangle[0] : rectangle[2]] = 1

        print('-' * 50)
        print(roi_mask)
        return roi_mask 

    def preprocess_image(self):

        img = self.transforms(self.image)

        return [img]

    def user_click(self):
        '''
        Get user input for object to remove

        Returns the rectangle bounding box give by user as two points
        '''
        ref_point = []
        cache=None
        draw = False


        def click(event, x, y, flags, param):
            nonlocal ref_point,cache,img, draw
            if event == cv2.EVENT_LBUTTONDOWN:
                draw = True
                ref_point = [x, y]
                cache = copy.deepcopy(img)

            elif event == cv2.EVENT_MOUSEMOVE:
                if draw:
                    img = copy.deepcopy(cache)
                    cv2.rectangle(img, (ref_point[0], ref_point[1]), (x,y), (0, 255, 0), 2)
                    cv2.imshow('image',img)


            elif event == cv2.EVENT_LBUTTONUP:
                draw = False
                ref_point += [x,y]
                ref_point.append((x, y))
                cv2.rectangle(img, (ref_point[0], ref_point[1]), (ref_point[2], ref_point[3]), (0, 255, 0), 2)
                cv2.imshow("image", img)


        img = self.image_orig[0].permute(1,2,0).numpy()
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        clone = img.copy()

        cv2.namedWindow("image")

        cv2.setMouseCallback('image', click)

        while True:
            cv2.imshow("image", img)
            key = cv2.waitKey(1) & 0xFF
        
            if key == ord("r"):
                img = clone.copy()
        
            elif key == ord("c"):
                break
        cv2.destroyAllWindows()
        
        return ref_point
    
    def inpaint(self):
        output = self.inpaintModel.infer(self.image_orig[0], self.highest_prob_mask, return_vals=['inpainted'])
        return output[0]