import json
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import numpy as np
import cv2
import os

def visualize_detections(image, detections, save_path=None):
    """Visualize object detections on image"""
    fig, ax = plt.subplots(1, figsize=(12, 8))
    ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    
    for detection in detections:
        bbox = detection['bbox']
        confidence = detection['confidence']
        class_name = detection['class_name']
        
        # Create rectangle patch
        rect = patches.Rectangle((bbox[0], bbox[1]), bbox[2]-bbox[0], bbox[3]-bbox[1],
                               linewidth=2, edgecolor='r', facecolor='none')
        ax.add_patch(rect)
        
        # Add label
        label = f"{class_name}: {confidence:.2f}"
        ax.text(bbox[0], bbox[1]-10, label, color='red', fontsize=12, weight='bold',
               bbox=dict(facecolor='white', alpha=0.7))
    
    ax.axis('off')
    ax.set_title(f'Object Detection Results - {len(detections)} objects found')
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', pad_inches=0, dpi=300)
        print(f"Visualization saved to: {save_path}")
    
    plt.show()

def save_results(detections, output_path):
    """Save detection results to JSON"""
    results = {
        'detections': detections,
        'total_objects': len(detections),
        'object_counts': {}
    }
    
    # Count objects by class
    for det in detections:
        class_name = det['class_name']
        results['object_counts'][class_name] = results['object_counts'].get(class_name, 0) + 1
    
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"Detection results saved to: {output_path}")

def create_directory_structure():
    """Create the complete directory structure"""
    directories = [
        'data/raw/test_images',
        'data/raw/test_videos',
        'data/processed/detections',
        'data/processed/results',
        'data/datasets/training/images',
        'data/datasets/training/labels',
        'data/datasets/validation/images',
        'data/datasets/validation/labels',
        'models/trained_models',
        'config',
        'src',
        'templates',
        'uploads',
        'outputs'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"Created directory: {directory}")
    
    print("Directory structure created successfully!")

if __name__ == "__main__":
    create_directory_structure()