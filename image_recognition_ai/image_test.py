# detect.py
from ultralytics import YOLO
from PIL import Image
import cv2

# Path to your image
IMAGE_PATH = './test-image.jpg'

def detect_objects():
    try:
        print("Loading YOLO model...")
        # Load YOLOv8 model (downloads automatically on first run)
        model = YOLO('yolov8n.pt')  # 'n' = nano (fastest), can use 's', 'm', 'l', 'x' for more accuracy
        
        print("Reading image...")
        # Read the image
        image = Image.open(IMAGE_PATH)
        
        print("Detecting objects...")
        # Run detection
        results = model(image)
        
        # Get the first result (we only have one image)
        result = results[0]
        
        # Print detections
        print("\n=== Object Detection Results ===")
        print(f"Found {len(result.boxes)} objects:\n")
        
        # Loop through detected objects
        for box in result.boxes:
            # Get class name
            class_id = int(box.cls[0])
            class_name = result.names[class_id]
            
            # Get confidence score
            confidence = float(box.conf[0])
            
            # Print detection
            print(f"• {class_name}: {confidence * 100:.2f}% confidence")
        
        # Optional: Save image with bounding boxes
        print("\nSaving result with bounding boxes...")
        output_path = './output-detected.jpg'
        annotated_image = result.plot()  # Draw boxes on image
        cv2.imwrite(output_path, annotated_image)
        print(f"Saved to: {output_path}")
        
    except FileNotFoundError:
        print(f"Error: Image file '{IMAGE_PATH}' not found")
    except Exception as error:
        print(f"Error: {error}")

if __name__ == "__main__":
    detect_objects()