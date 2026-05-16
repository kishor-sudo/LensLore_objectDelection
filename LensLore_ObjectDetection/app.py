# corrected app.py (save-first strategy for uploaded images)
from flask import Flask, render_template, request, jsonify, redirect, url_for, send_file
import cv2
import numpy as np
import base64
import os
import random
import time
import json
from datetime import datetime
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.pdfgen import canvas
import io

app = Flask(__name__)

# Try to import AI modules, but provide fallback
AI_AVAILABLE = False
try:
    import torch
    from ultralytics import YOLO
    AI_AVAILABLE = True
    print("✅ AI modules loaded successfully")
    # Load YOLO model
    model = YOLO('yolov8n.pt')
    print("✅ YOLOv8 model loaded successfully")
except ImportError as e:
    print(f"⚠️  AI modules not available: {e}")
    print("🔧 To enable real AI detection, run: pip install torch ultralytics")
    AI_AVAILABLE = False
except Exception as e:
    print(f"⚠️  Error loading AI model: {e}")
    AI_AVAILABLE = False

# Create necessary directories
os.makedirs('uploads', exist_ok=True)
os.makedirs('outputs', exist_ok=True)
os.makedirs('static/results', exist_ok=True)
os.makedirs('reports', exist_ok=True)

# Global variable to store latest results
latest_results = {}

# Scene detection rules based on object combinations
SCENE_RULES = {
    'beach': {
        'objects': ['person', 'sand', 'ocean', 'water', 'boat', 'surfboard', 'umbrella'],
        'min_objects': 2,
        'description': '🏖️ Beach Scene'
    },
    'office': {
        'objects': ['laptop', 'chair', 'keyboard', 'mouse', 'desk', 'computer', 'monitor'],
        'min_objects': 3,
        'description': '🏢 Office Environment'
    },
    'park': {
        'objects': ['person', 'tree', 'bench', 'dog', 'grass', 'bicycle'],
        'min_objects': 2,
        'description': '🌳 Public Park'
    },
    'street': {
        'objects': ['car', 'person', 'traffic light', 'bus', 'truck', 'motorcycle', 'bicycle'],
        'min_objects': 3,
        'description': '🚗 Street Scene'
    },
    'kitchen': {
        'objects': ['bottle', 'cup', 'knife', 'spoon', 'bowl', 'refrigerator', 'oven'],
        'min_objects': 3,
        'description': '👨‍🍳 Kitchen Area'
    },
    'living_room': {
        'objects': ['chair', 'couch', 'tv', 'vase', 'book', 'lamp'],
        'min_objects': 2,
        'description': '🛋️ Living Room'
    },
    'restaurant': {
        'objects': ['dining table', 'chair', 'bottle', 'cup', 'wine glass', 'fork', 'knife'],
        'min_objects': 3,
        'description': '🍽️ Restaurant'
    },
    'classroom': {
        'objects': ['person', 'chair', 'book', 'laptop', 'backpack'],
        'min_objects': 3,
        'description': '🎓 Classroom'
    },
    'construction': {
        'objects': ['person', 'hard hat', 'truck', 'machine', 'tool'],
        'min_objects': 2,
        'description': '🏗️ Construction Site'
    },
    'sports': {
        'objects': ['person', 'sports ball', 'frisbee', 'tennis racket', 'skis'],
        'min_objects': 2,
        'description': '⚽ Sports Activity'
    }
}

def detect_scene(detections):
    """Detect the scene/situation based on detected objects"""
    detected_objects = [det['class_name'].lower() for det in detections]
    
    best_scene = None
    best_score = 0
    
    for scene_name, scene_data in SCENE_RULES.items():
        matching_objects = [obj for obj in detected_objects if obj in scene_data['objects']]
        score = len(matching_objects)
        
        if score >= scene_data['min_objects'] and score > best_score:
            best_score = score
            best_scene = scene_data['description']
    
    # If no specific scene detected, provide a general description
    if not best_scene:
        if len(detected_objects) == 0:
            return "🔍 No objects detected"
        elif len(detected_objects) == 1:
            return f"📸 Single object: {detected_objects[0]}"
        else:
            # Create a general description based on top objects
            top_objects = list(set(detected_objects))[:3]
            return f"📷 General Scene with {', '.join(top_objects)}"
    
    return best_scene

def detect_objects_ai(image):
    """Real object detection using YOLO"""
    try:
        results = model(image)
        detections = []
        
        for result in results:
            if result.boxes is not None:
                boxes = result.boxes
                for box in boxes:
                    detection = {
                        'bbox': box.xyxy[0].cpu().numpy().tolist(),
                        'confidence': float(box.conf[0].cpu().numpy()),
                        'class_id': int(box.cls[0].cpu().numpy()),
                        'class_name': model.names[int(box.cls[0].cpu().numpy())]
                    }
                    detections.append(detection)
        
        annotated_image = results[0].plot()
        return detections, annotated_image
    except Exception as e:
        print(f"Error in AI detection: {e}")
        # Fallback to demo mode if AI fails
        return detect_objects_demo(image)

def detect_objects_demo(image):
    """Demo object detection for when AI is not available"""
    height, width = image.shape[:2]
    demo_classes = ['person', 'car', 'bicycle', 'dog', 'cat', 'chair', 'laptop', 'bottle', 'cell phone', 'book', 'cup', 'keyboard', 'dining table', 'tv', 'couch']
    
    detections = []
    num_detections = random.randint(2, 8)
    
    for _ in range(num_detections):
        class_name = random.choice(demo_classes)
        confidence = round(random.uniform(0.6, 0.95), 3)
        
        # Generate random bounding box (ensure it's within image bounds)
        box_width = random.randint(80, 200)
        box_height = random.randint(80, 200)
        x1 = random.randint(20, width - box_width - 20)
        y1 = random.randint(20, height - box_height - 20)
        x2 = x1 + box_width
        y2 = y1 + box_height
        
        detections.append({
            'class_name': class_name,
            'confidence': confidence,
            'bbox': [x1, y1, x2, y2],
            'class_id': demo_classes.index(class_name)
        })
        
        # Draw bounding boxes and labels
        color = (0, 255, 0)  # Green
        thickness = 2
        
        # Draw rectangle
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
        
        # Draw label background
        label = f'{class_name}: {confidence:.2f}'
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        cv2.rectangle(image, (x1, y1 - label_size[1] - 10), (x1 + label_size[0], y1), color, -1)
        
        # Draw label text
        cv2.putText(image, label, (x1, y1 - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    return detections, image

def save_uploaded_file(file):
    """Save uploaded file and return its path"""
    timestamp = int(time.time())
    # sanitize filename a bit
    safe_name = file.filename.replace(" ", "_")
    filename = f"{timestamp}_{safe_name}"
    filepath = os.path.join('uploads', filename)
    # If file is a Werkzeug FileStorage, file.save works. If it's already consumed, ensure stream is at start.
    try:
        # attempt to reset stream position if available
        if hasattr(file, 'stream'):
            try:
                file.stream.seek(0)
            except Exception:
                pass
        file.save(filepath)
    except Exception as e:
        # As a fallback, try writing raw bytes if present
        try:
            data = file.read()
            with open(filepath, 'wb') as f:
                f.write(data)
        except Exception as e2:
            print(f"Failed to save uploaded file: {e} / {e2}")
            raise
    return filepath

def generate_results_data(detections, processing_time, filename, mode, image_data, annotated_image_path):
    """Generate structured results data for the results page"""
    # Count objects by class
    object_counts = {}
    for detection in detections:
        class_name = detection['class_name']
        object_counts[class_name] = object_counts.get(class_name, 0) + 1
    
    # Sort detections by confidence
    sorted_detections = sorted(detections, key=lambda x: x['confidence'], reverse=True)
    
    # Detect scene/situation
    scene_description = detect_scene(detections)
    
    # Prepare results data
    results_data = {
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'filename': filename,
        'total_objects': len(detections),
        'object_counts': object_counts,
        'detections': sorted_detections,
        'processing_time': processing_time,
        'mode': mode,
        'unique_objects': len(object_counts),
        'image_data': image_data,  # Base64 encoded image
        'scene_description': scene_description,
        'annotated_image_path': annotated_image_path,
        'report_id': int(time.time())
    }
    
    return results_data

def generate_pdf_report(results_data):
    """Generate a PDF report for the detection results"""
    try:
        # Create PDF filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        pdf_filename = f"LensLore_Report_{timestamp}.pdf"
        pdf_path = os.path.join('reports', pdf_filename)
        
        # Create PDF document
        doc = SimpleDocTemplate(pdf_path, pagesize=A4, topMargin=0.5*inch)
        styles = getSampleStyleSheet()
        
        # Custom styles
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=18,
            spaceAfter=30,
            textColor=colors.HexColor('#2c3e50'),
            alignment=1  # Center aligned
        )
        
        heading_style = ParagraphStyle(
            'CustomHeading',
            parent=styles['Heading2'],
            fontSize=14,
            spaceAfter=12,
            textColor=colors.HexColor('#3498db')
        )
        
        # Story to hold PDF content
        story = []
        
        # Title
        title = Paragraph("LENS LORE - OBJECT DETECTION REPORT", title_style)
        story.append(title)
        story.append(Spacer(1, 0.2*inch))
        
        # Report metadata
        metadata_data = [
            ['Report ID:', f"LL{results_data['report_id']}"],
            ['Analysis Date:', results_data['timestamp']],
            ['Original File:', results_data['filename']],
            ['Detection Mode:', results_data['mode'] + ' Mode'],
            ['Processing Time:', f"{results_data['processing_time']} seconds"],
            ['Scene Detected:', results_data['scene_description']]
        ]
        
        metadata_table = Table(metadata_data, colWidths=[2*inch, 3*inch])
        metadata_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#3498db')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#f8f9fa')),
            ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 1), (-1, -1), 10),
            ('GRID', (0, 0), (-1, -1), 1, colors.grey)
        ]))
        story.append(metadata_table)
        story.append(Spacer(1, 0.3*inch))
        
        # Detection Summary
        summary_heading = Paragraph("DETECTION SUMMARY", heading_style)
        story.append(summary_heading)
        
        summary_data = [
            ['Total Objects Detected:', str(results_data['total_objects'])],
            ['Unique Object Types:', str(results_data['unique_objects'])],
            ['Detection Confidence:', 'High' if results_data['mode'] == 'AI' else 'Demo']
        ]
        
        summary_table = Table(summary_data, colWidths=[2.5*inch, 2.5*inch])
        summary_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#e8f4fc')),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 11),
            ('GRID', (0, 0), (-1, -1), 1, colors.grey)
        ]))
        story.append(summary_table)
        story.append(Spacer(1, 0.3*inch))
        
        # Object Details
        objects_heading = Paragraph("DETECTED OBJECTS DETAILS", heading_style)
        story.append(objects_heading)
        
        # Prepare object data for table
        object_data = [['Object', 'Count', 'Max Confidence']]
        for obj_name, count in results_data['object_counts'].items():
            max_confidence = max([det['confidence'] for det in results_data['detections'] if det['class_name'] == obj_name])
            object_data.append([obj_name.capitalize(), str(count), f"{max_confidence:.1%}"])
        
        objects_table = Table(object_data, colWidths=[2*inch, 1.5*inch, 2*inch])
        objects_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#27ae60')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#f8f9fa')),
            ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
            ('GRID', (0, 0), (-1, -1), 1, colors.grey)
        ]))
        story.append(objects_table)
        story.append(Spacer(1, 0.3*inch))
        
        # Individual Detections
        if len(results_data['detections']) > 0:
            detections_heading = Paragraph("INDIVIDUAL DETECTION RESULTS", heading_style)
            story.append(detections_heading)
            
            detection_data = [['Object', 'Confidence', 'Bounding Box']]
            for i, detection in enumerate(results_data['detections'][:10]):  # Show first 10
                bbox = [int(coord) for coord in detection['bbox']]
                detection_data.append([
                    detection['class_name'].capitalize(),
                    f"{detection['confidence']:.1%}",
                    f"[{bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]}]"
                ])
            
            detections_table = Table(detection_data, colWidths=[1.5*inch, 1.5*inch, 2.5*inch])
            detections_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e67e22')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 11),
                ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#f8f9fa')),
                ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
                ('FONTSIZE', (0, 1), (-1, -1), 9),
                ('GRID', (0, 0), (-1, -1), 1, colors.grey)
            ]))
            story.append(detections_table)
        
        # Footer
        story.append(Spacer(1, 0.5*inch))
        footer = Paragraph(
            f"Generated by Lens Lore Object Detection System<br/>"
            f"Report ID: LL{results_data['report_id']} • {results_data['timestamp']}",
            ParagraphStyle(
                'Footer',
                parent=styles['Normal'],
                fontSize=8,
                textColor=colors.grey,
                alignment=1
            )
        )
        story.append(footer)
        
        # Build PDF
        doc.build(story)
        return pdf_path
        
    except Exception as e:
        print(f"Error generating PDF report: {e}")
        return None

def generate_json_report(results_data):
    """Generate JSON report for data analysis"""
    try:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        json_filename = f"LensLore_Data_{timestamp}.json"
        json_path = os.path.join('reports', json_filename)
        
        # Create comprehensive JSON data
        report_data = {
            'report_metadata': {
                'report_id': f"LL{results_data['report_id']}",
                'timestamp': results_data['timestamp'],
                'system_version': 'Lens Lore v1.0',
                'detection_mode': results_data['mode']
            },
            'file_info': {
                'original_filename': results_data['filename'],
                'processing_time': results_data['processing_time'],
                'scene_description': results_data['scene_description']
            },
            'detection_results': {
                'total_objects': results_data['total_objects'],
                'unique_objects': results_data['unique_objects'],
                'object_counts': results_data['object_counts'],
                'detections': results_data['detections']
            },
            'analysis_metrics': {
                'average_confidence': sum([det['confidence'] for det in results_data['detections']]) / len(results_data['detections']) if results_data['detections'] else 0,
                'most_common_object': max(results_data['object_counts'].items(), key=lambda x: x[1])[0] if results_data['object_counts'] else 'None',
                'detection_quality': 'High' if results_data['mode'] == 'AI' else 'Demo'
            }
        }
        
        with open(json_path, 'w') as f:
            json.dump(report_data, f, indent=2)
        
        return json_path
        
    except Exception as e:
        print(f"Error generating JSON report: {e}")
        return None

@app.route('/')
def index():
    mode = "AI" if AI_AVAILABLE else "DEMO"
    return render_template('index.html', mode=mode)

@app.route('/detect', methods=['POST'])
def detect_objects():
    try:
        print("\n" + "="*60)
        print("📥 Processing image upload...")
        
        if 'image' not in request.files:
            print("❌ No image in request.files")
            return jsonify({'error': 'No image uploaded'}), 400
        
        file = request.files['image']
        print(f"✅ File received: {file.filename}")
        
        if file.filename == '':
            print("❌ Empty filename")
            return jsonify({'error': 'No image selected'}), 400
        
        # Validate file type
        allowed_extensions = {'jpg', 'jpeg', 'png', 'bmp', 'gif'}
        file_extension = file.filename.rsplit('.', 1)[1].lower() if '.' in file.filename else ''
        if file_extension not in allowed_extensions:
            print(f"❌ Invalid file type: {file_extension}")
            return jsonify({'error': f'Invalid file type. Allowed: {", ".join(allowed_extensions)}'}), 400
        
        # ---------------------------
        # NEW: Save uploaded file first and then read with OpenCV
        # ---------------------------
        try:
            original_path = save_uploaded_file(file)
            print(f"✅ File saved to: {original_path}")
        except Exception as e:
            print(f"❌ Failed to save uploaded file: {e}")
            import traceback
            traceback.print_exc()
            return jsonify({'error': 'Failed to save uploaded file'}), 500
        
        if not os.path.exists(original_path):
            print(f"❌ Saved file not found at: {original_path}")
            return jsonify({'error': 'Saved file not found'}), 500
        
        # Read using cv2.imread (safer than file.read() + imdecode in many environments)
        print(f"📖 Reading image with cv2.imread...")
        image = cv2.imread(original_path, cv2.IMREAD_COLOR)
        if image is None:
            print(f"❌ cv2.imread failed for file: {original_path}")
            return jsonify({'error': 'Could not process the uploaded image (cv2 failed to decode)'}), 400
        print(f"✅ Image loaded successfully. Shape: {image.shape}")
        # ---------------------------
        
        # Choose detection method
        start_time = time.time()
        print(f"🔍 Running detection in {('AI' if AI_AVAILABLE else 'DEMO')} mode...")
        try:
            if AI_AVAILABLE:
                detections, annotated_image = detect_objects_ai(image)
                mode = "AI"
            else:
                detections, annotated_image = detect_objects_demo(image)
                mode = "DEMO"
            processing_time = time.time() - start_time
            print(f"✅ Detection completed: Found {len(detections)} objects in {processing_time:.2f}s")
        except Exception as e:
            print(f"❌ Detection error: {e}")
            import traceback
            traceback.print_exc()
            return jsonify({'error': f'Detection failed: {str(e)}'}), 500
        
        # Save processed image
        print(f"💾 Saving processed image...")
        try:
            timestamp = int(time.time())
            processed_filename = f"detected_{timestamp}_{os.path.basename(original_path)}"
            processed_path = os.path.join('outputs', processed_filename)
            cv2.imwrite(processed_path, annotated_image)
            print(f"✅ Processed image saved to: {processed_path}")
        except Exception as e:
            print(f"⚠️  Warning: Could not save processed image: {e}")
            processed_path = None
        
        # Convert to base64 for display
        print(f"📦 Encoding image to base64...")
        try:
            _, buffer = cv2.imencode('.jpg', annotated_image)
            encoded_image = base64.b64encode(buffer).decode('utf-8')
            print(f"✅ Image encoded successfully")
        except Exception as e:
            print(f"❌ Encoding error: {e}")
            import traceback
            traceback.print_exc()
            return jsonify({'error': f'Image encoding failed: {str(e)}'}), 500
        
        # Generate results data for results page
        print(f"📊 Generating results data...")
        try:
            global latest_results
            latest_results = generate_results_data(
                detections, processing_time, os.path.basename(original_path), mode, encoded_image, processed_path
            )
            print(f"✅ Results data generated")
        except Exception as e:
            print(f"❌ Results generation error: {e}")
            import traceback
            traceback.print_exc()
            return jsonify({'error': f'Results generation failed: {str(e)}'}), 500
        
        # Generate reports
        print(f"📄 Generating PDF and JSON reports...")
        try:
            pdf_report_path = generate_pdf_report(latest_results)
            json_report_path = generate_json_report(latest_results)
            print(f"✅ Reports generated successfully")
        except Exception as e:
            print(f"⚠️  Warning: Report generation failed: {e}")
            pdf_report_path = None
            json_report_path = None
        
        # Save results to JSON file
        print(f"💾 Saving results JSON...")
        try:
            results_json_path = os.path.join('outputs', f"results_{timestamp}.json")
            with open(results_json_path, 'w') as f:
                json.dump(latest_results, f, indent=2)
            print(f"✅ Results saved to: {results_json_path}")
        except Exception as e:
            print(f"⚠️  Warning: Could not save results JSON: {e}")
        
        # Store report paths in latest_results
        latest_results['pdf_report_path'] = pdf_report_path
        latest_results['json_report_path'] = json_report_path
        
        # Return success response with redirect URL
        response_data = {
            'success': True,
            'redirect_url': '/results'
        }
        
        print(f"✅ Detection completed: {len(detections)} objects found in {processing_time:.2f}s")
        print(f"🏞️  Scene detected: {latest_results['scene_description']}")
        print(f"📄 Reports generated: PDF={pdf_report_path is not None}, JSON={json_report_path is not None}")
        print("="*60 + "\n")
        
        return jsonify(response_data)
    
    except Exception as e:
        print(f"❌ Error in detection: {str(e)}")
        import traceback
        traceback.print_exc()
        print("="*60 + "\n")
        return jsonify({'error': f'Processing error: {str(e)}'}), 500

@app.route('/results')
def results_page():
    """Separate results page with big bold object names"""
    if not latest_results:
        return redirect(url_for('index'))
    
    return render_template('results.html', results=latest_results)

@app.route('/download/pdf')
def download_pdf():
    """Download PDF report"""
    if not latest_results or 'pdf_report_path' not in latest_results:
        return "No report available", 404
    
    pdf_path = latest_results['pdf_report_path']
    if pdf_path and os.path.exists(pdf_path):
        return send_file(pdf_path, as_attachment=True, download_name=f"LensLore_Report_{latest_results['report_id']}.pdf")
    else:
        return "PDF report not found", 404

@app.route('/download/json')
def download_json():
    """Download JSON report"""
    if not latest_results or 'json_report_path' not in latest_results:
        return "No report available", 404
    
    json_path = latest_results['json_report_path']
    if json_path and os.path.exists(json_path):
        return send_file(json_path, as_attachment=True, download_name=f"LensLore_Data_{latest_results['report_id']}.json")
    else:
        return "JSON report not found", 404

@app.route('/new-detection')
def new_detection():
    """Clear results and start new detection"""
    global latest_results
    latest_results = {}
    return redirect(url_for('index'))

if __name__ == '__main__':
    print("=" * 60)
    print("🔍 LENS LORE - Intelligent Object Detection System")
    print("=" * 60)
    
    # Install reportlab if not available
    try:
        from reportlab.lib.pagesizes import letter
        print("✅ ReportLab available for PDF generation")
    except ImportError:
        print("📦 Installing ReportLab for PDF reports...")
        import subprocess
        subprocess.check_call(['pip', 'install', 'reportlab'])
        print("✅ ReportLab installed successfully")
    
    if AI_AVAILABLE:
        print("✅ Running in AI MODE")
        print("   🤖 Powered by PyTorch + YOLOv8")
        print("   🎯 Real object detection enabled")
    else:
        print("🔶 Running in DEMO MODE")
        print("   🎭 Simulated object detection")
        print("   💡 Install PyTorch for real AI detection:")
        print("      pip install torch ultralytics")
    
    print("\n📊 Report Features:")
    print("   ✅ PDF Report Generation")
    print("   ✅ JSON Data Export")
    print("   ✅ Scene Detection")
    print("   ✅ Statistical Analysis")
    
    print("\n🚀 Starting web server...")
    print("   📱 Open your browser and navigate to:")
    print("      http://localhost:5000")
    print("=" * 60)
    
    # Set maximum file upload size to 16MB
    app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
    
    # Run the application
    app.run(debug=True, host='0.0.0.0', port=5000)
