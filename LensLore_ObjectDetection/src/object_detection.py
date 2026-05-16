import cv2
import torch
import numpy as np
from ultralytics import YOLO
import time
import os
import yaml
from src.utils import visualize_detections, save_results

class ObjectDetector:
    def __init__(self, model_path=None, config_path="config/config.yaml"):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Using device: {self.device}")
        
        # Load configuration
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        # Load model
        if model_path and os.path.exists(model_path):
            self.model = YOLO(model_path)
            print(f"Loaded custom model: {model_path}")
        else:
            self.model = YOLO('yolov8n.pt')
            print("Loaded default YOLOv8n model")
        
        self.model.to(self.device)
        
        # Create output directory
        os.makedirs(self.config['detection']['output_dir'], exist_ok=True)
    
    def detect_objects(self, image):
        """Detect objects in a single image"""
        try:
            results = self.model(image, conf=self.config['model']['confidence_threshold'])
            
            detections = []
            for result in results:
                if result.boxes is not None:
                    boxes = result.boxes
                    for box in boxes:
                        detection = {
                            'bbox': box.xyxy[0].cpu().numpy().tolist(),
                            'confidence': float(box.conf[0].cpu().numpy()),
                            'class_id': int(box.cls[0].cpu().numpy()),
                            'class_name': self.model.names[int(box.cls[0].cpu().numpy())]
                        }
                        detections.append(detection)
            
            annotated_image = results[0].plot()
            return detections, annotated_image
        
        except Exception as e:
            print(f"Error in object detection: {e}")
            return [], image
    
    def real_time_detection(self, source=0):
        """Real-time object detection using webcam or video"""
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print(f"Error: Could not open video source {source}")
            return
        
        print("Starting real-time detection... Press 'q' to quit.")
        
        while True:
            start_time = time.time()
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame")
                break
            
            # Perform detection
            detections, annotated_frame = self.detect_objects(frame)
            
            # Calculate and display FPS
            fps = 1 / (time.time() - start_time)
            cv2.putText(annotated_frame, f'FPS: {int(fps)}', 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Display object count
            cv2.putText(annotated_frame, f'Objects: {len(detections)}', 
                       (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            cv2.imshow('Lens Lore - Real-time Object Detection', annotated_frame)
            
            # Press 'q' to quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
    
    def process_image(self, image_path):
        """Process a single image and save results"""
        if not os.path.exists(image_path):
            print(f"Error: Image path {image_path} does not exist")
            return
        
        print(f"Processing image: {image_path}")
        image = cv2.imread(image_path)
        if image is None:
            print(f"Error: Could not load image from {image_path}")
            return
        
        detections, annotated_image = self.detect_objects(image)
        
        # Save results
        output_path = os.path.join(self.config['detection']['output_dir'], 
                                 f"detected_{os.path.basename(image_path)}")
        cv2.imwrite(output_path, annotated_image)
        
        # Save detection data
        json_path = output_path.replace('.jpg', '.json').replace('.png', '.json')
        save_results(detections, json_path)
        
        print(f"Detection completed! Found {len(detections)} objects")
        print(f"Results saved to: {output_path}")
        
        # Print detections
        for det in detections:
            print(f"  - {det['class_name']}: {det['confidence']:.2f}")
        
        return detections, annotated_image

if __name__ == "__main__":
    detector = ObjectDetector()
    print("Object Detector initialized successfully!")