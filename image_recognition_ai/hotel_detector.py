"""
Hotel Inventory Detection System
Real-time detection and logging of hotel items
"""

from ultralytics import YOLO
from datetime import datetime
import json
from pathlib import Path
import cv2

class HotelInventoryDetector:
    def __init__(self, model_path, confidence_threshold=0.5):
        """
        Initialize detector
        
        Args:
            model_path: Path to trained model (.pt file)
            confidence_threshold: Minimum confidence for detections
        """
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
        self.log_file = Path("../logs/inventory_log.json")
        self.log_file.parent.mkdir(exist_ok=True)
        
    def detect_items(self, image_path, room_number=None):
        """
        Detect items in an image
        
        Args:
            image_path: Path to image
            room_number: Hotel room number (optional)
            
        Returns:
            Dictionary with detection results
        """
        print(f"Analyzing: {image_path}")
        
        # Run detection
        results = self.model(image_path, conf=self.confidence_threshold)
        result = results[0]
        
        # Parse detections
        detections = []
        item_counts = {}
        
        for box in result.boxes:
            class_id = int(box.cls[0])
            class_name = result.names[class_id]
            confidence = float(box.conf[0])
            
            # Count items
            if class_name not in item_counts:
                item_counts[class_name] = 0
            item_counts[class_name] += 1
            
            detections.append({
                'item': class_name,
                'confidence': round(confidence, 3),
                'bbox': box.xyxy[0].tolist()
            })
        
        # Create result summary
        result_data = {
            'timestamp': datetime.now().isoformat(),
            'room_number': room_number,
            'image': str(image_path),
            'total_items_detected': len(detections),
            'item_counts': item_counts,
            'detections': detections
        }
        
        # Log results
        self._log_detection(result_data)
        
        # Print summary
        self._print_summary(result_data)
        
        return result_data
    
    def _log_detection(self, result_data):
        """Save detection to log file"""
        # Load existing logs
        if self.log_file.exists():
            with open(self.log_file, 'r') as f:
                logs = json.load(f)
        else:
            logs = []
        
        # Append new detection
        logs.append(result_data)
        
        # Save
        with open(self.log_file, 'w') as f:
            json.dump(logs, f, indent=2)
    
    def _print_summary(self, result_data):
        """Print detection summary"""
        print("\n" + "="*50)
        print(f"ROOM {result_data['room_number'] or 'Unknown'} - INVENTORY CHECK")
        print("="*50)
        print(f"Time: {result_data['timestamp']}")
        print(f"\nItems Detected: {result_data['total_items_detected']}")
        print("\nItem Counts:")
        for item, count in result_data['item_counts'].items():
            print(f"  • {item}: {count}")
        print("="*50 + "\n")
    
    def save_annotated_image(self, image_path, output_path):
        """Save image with bounding boxes drawn"""
        results = self.model(image_path)
        annotated = results[0].plot()
        cv2.imwrite(output_path, annotated)
        print(f"Saved annotated image: {output_path}")
    
    def get_inventory_report(self, room_number=None):
        """Generate inventory report from logs"""
        if not self.log_file.exists():
            return "No logs found"
        
        with open(self.log_file, 'r') as f:
            logs = json.load(f)
        
        # Filter by room if specified
        if room_number:
            logs = [log for log in logs if log.get('room_number') == room_number]
        
        # Generate report
        report = {
            'total_checks': len(logs),
            'rooms_checked': len(set(log.get('room_number') for log in logs if log.get('room_number'))),
            'recent_checks': logs[-5:] if len(logs) > 5 else logs
        }
        
        return report

# Usage example
if __name__ == "__main__":
    # Path to your trained model
    MODEL_PATH = "../models/hotel-inventory-model/weights/best.pt"
    
    # Initialize detector
    detector = HotelInventoryDetector(
        model_path=MODEL_PATH,
        confidence_threshold=0.5
    )
    
    # Detect items in a room photo
    results = detector.detect_items(
        image_path="../test-images/room-301.jpg",
        room_number="301"
    )
    
    # Save annotated image
    detector.save_annotated_image(
        image_path="../test-images/room-301.jpg",
        output_path="../output/room-301-detected.jpg"
    )
    
    # Get inventory report
    report = detector.get_inventory_report(room_number="301")
    print(json.dumps(report, indent=2))
