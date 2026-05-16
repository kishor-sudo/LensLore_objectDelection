#!/usr/bin/env python3

from src.object_detection import ObjectDetector
import argparse
import os

def main():
    parser = argparse.ArgumentParser(description='Object Detection with Lens Lore')
    parser.add_argument('--source', type=str, required=True,
                       help='Image/Video path, directory path, or webcam ID (0 for webcam)')
    parser.add_argument('--model', type=str, default=None,
                       help='Path to trained model weights')
    parser.add_argument('--output', type=str, default='outputs',
                       help='Output directory for results')
    
    args = parser.parse_args()
    
    # Initialize detector
    detector = ObjectDetector(model_path=args.model)
    
    print("=" * 50)
    print("LENS LORE - Object Detection System")
    print("=" * 50)
    
    # Check source type and process accordingly
    if args.source.isdigit():
        # Webcam
        print(f"Starting webcam detection (Camera {args.source})...")
        print("Press 'q' to quit")
        detector.real_time_detection(source=int(args.source))
    
    elif os.path.isfile(args.source):
        # Single file (image or video)
        if args.source.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
            # Image file
            detector.process_image(args.source)
        elif args.source.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
            # Video file
            print(f"Processing video: {args.source}")
            # Video processing would be implemented here
            print("Video processing feature coming soon!")
        else:
            print(f"Unsupported file format: {args.source}")
    
    elif os.path.isdir(args.source):
        # Directory of images
        print(f"Processing all images in directory: {args.source}")
        supported_formats = ('.jpg', '.jpeg', '.png', '.bmp')
        image_files = [f for f in os.listdir(args.source) 
                      if f.lower().endswith(supported_formats)]
        
        if not image_files:
            print("No supported image files found in directory")
            return
        
        print(f"Found {len(image_files)} images to process")
        
        for i, image_file in enumerate(image_files, 1):
            image_path = os.path.join(args.source, image_file)
            print(f"\nProcessing image {i}/{len(image_files)}: {image_file}")
            detector.process_image(image_path)
    
    else:
        print(f"Error: Source {args.source} not found")
        return
    
    print("=" * 50)
    print("Detection completed!")
    print("=" * 50)

if __name__ == "__main__":
    main()