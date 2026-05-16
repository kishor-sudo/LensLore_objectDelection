#!/usr/bin/env python3

from src.model_training import ModelTrainer
import argparse
import os

def main():
    parser = argparse.ArgumentParser(description='Train Object Detection Model')
    parser.add_argument('--data', type=str, required=True, 
                       help='Path to data.yaml file')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=16,
                       help='Batch size for training')
    parser.add_argument('--model', type=str, default='yolov8n',
                       help='Model to use (yolov8n, yolov8s, yolov8m, etc.)')
    
    args = parser.parse_args()
    
    # Check if data file exists
    if not os.path.exists(args.data):
        print(f"Error: Data file {args.data} does not exist")
        return
    
    # Initialize trainer
    trainer = ModelTrainer()
    
    print("=" * 50)
    print("LENS LORE - Model Training")
    print("=" * 50)
    
    # Train model
    results = trainer.train_model(args.data)
    
    print("=" * 50)
    print("Training completed successfully!")
    print("=" * 50)

if __name__ == "__main__":
    main()