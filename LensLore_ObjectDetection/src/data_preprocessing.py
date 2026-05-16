import cv2
import numpy as np
import os
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2

class DataPreprocessor:
    def __init__(self, image_size=640):
        self.image_size = image_size
        self.transform = A.Compose([
            A.Resize(image_size, image_size),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.2),
            A.Normalize(mean=[0.485, 0.456, 0.406], 
                       std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])
    
    def load_image(self, image_path):
        """Load and preprocess image"""
        try:
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not load image from {image_path}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            return image
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            return None
    
    def preprocess_image(self, image):
        """Apply transformations to image"""
        transformed = self.transform(image=image)
        return transformed['image']
    
    def resize_image(self, image, target_size=(640, 640)):
        """Resize image to target size"""
        return cv2.resize(image, target_size)
    
    def normalize_image(self, image):
        """Normalize image pixels to [0,1]"""
        return image / 255.0

if __name__ == "__main__":
    preprocessor = DataPreprocessor()
    print("Data Preprocessor initialized successfully!")