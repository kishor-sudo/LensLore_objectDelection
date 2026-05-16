import torch
import torch.nn as nn
from ultralytics import YOLO
import yaml
import os
import time

class ModelTrainer:
    def __init__(self, config_path="config/config.yaml"):
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        self.model_name = self.config['model']['name']
        self.model = None
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Using device: {self.device}")
    
    def setup_model(self):
        """Initialize YOLO model"""
        try:
            # Try loading custom model first, then fallback to pretrained
            custom_model_path = f"models/trained_models/{self.model_name}.pt"
            if os.path.exists(custom_model_path):
                self.model = YOLO(custom_model_path)
                print(f"Loaded custom model: {custom_model_path}")
            else:
                self.model = YOLO(f'{self.model_name}.pt')
                print(f"Loaded pretrained model: {self.model_name}")
        except Exception as e:
            print(f"Error loading model: {e}")
            # Load default YOLO model
            self.model = YOLO('yolov8n.pt')
            print("Loaded default YOLOv8n model")
    
    def train_model(self, data_yaml_path):
        """Train the object detection model"""
        if self.model is None:
            self.setup_model()
        
        training_config = self.config['training']
        
        print("Starting model training...")
        print(f"Training configuration:")
        print(f"  Epochs: {training_config['epochs']}")
        print(f"  Batch size: {training_config['batch_size']}")
        print(f"  Learning rate: {training_config['learning_rate']}")
        
        # Train the model
        start_time = time.time()
        
        results = self.model.train(
            data=data_yaml_path,
            epochs=training_config['epochs'],
            imgsz=self.config['model']['input_size'],
            batch=training_config['batch_size'],
            lr0=training_config['learning_rate'],
            device=self.device,
            project=training_config['save_dir'],
            name=f'{self.model_name}_training',
            save=True,
            exist_ok=True
        )
        
        training_time = time.time() - start_time
        print(f"Training completed in {training_time:.2f} seconds")
        
        return results
    
    def evaluate_model(self, data_yaml_path):
        """Evaluate model performance"""
        if self.model is None:
            self.setup_model()
        
        print("Evaluating model...")
        metrics = self.model.val(data=data_yaml_path)
        
        print("Evaluation Results:")
        print(f"  mAP50: {metrics.box.map50:.4f}")
        print(f"  mAP50-95: {metrics.box.map:.4f}")
        print(f"  Precision: {metrics.box.mp:.4f}")
        print(f"  Recall: {metrics.box.mr:.4f}")
        
        return metrics

if __name__ == "__main__":
    trainer = ModelTrainer()
    trainer.setup_model()
    print("Model Trainer initialized successfully!")