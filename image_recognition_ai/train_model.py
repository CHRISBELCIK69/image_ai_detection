"""
Hotel Inventory Model Training Script
Trains a custom YOLOv8 model on hotel inventory items
"""

from ultralytics import YOLO
import yaml
from pathlib import Path

class HotelModelTrainer:
    def __init__(self, data_yaml_path, model_size='n'):
        """
        Initialize trainer
        
        Args:
            data_yaml_path: Path to dataset YAML file
            model_size: Model size (n/s/m/l/x) - 'n' is fastest
        """
        self.data_yaml = data_yaml_path
        self.model_size = model_size
        self.model = YOLO(f'yolov8{model_size}.pt')
        
    def train(self, epochs=100, img_size=640, batch_size=16):
        """
        Train the model
        
        Args:
            epochs: Number of training iterations
            img_size: Input image size
            batch_size: Batch size (reduce if memory errors)
        """
        print(f"Starting training for {epochs} epochs...")
        
        results = self.model.train(
            data=self.data_yaml,
            epochs=epochs,
            imgsz=img_size,
            batch=batch_size,
            name='hotel-inventory-model',
            patience=20,  # Early stopping
            save=True,
            plots=True,   # Generate training plots
            device='cpu'  # Change to 0 for GPU
        )
        
        print("Training complete!")
        print(f"Best model saved to: runs/detect/hotel-inventory-model/weights/best.pt")
        return results
    
    def validate(self):
        """Validate the trained model"""
        print("Validating model...")
        metrics = self.model.val()
        
        print(f"\nValidation Results:")
        print(f"mAP50: {metrics.box.map50:.3f}")
        print(f"mAP50-95: {metrics.box.map:.3f}")
        
        return metrics

# Usage
if __name__ == "__main__":
    # Path to your dataset YAML (from Roboflow)
    DATA_YAML = "../dataset/data.yaml"
    
    # Initialize trainer
    trainer = HotelModelTrainer(
        data_yaml_path=DATA_YAML,
        model_size='n'  # Start with nano for speed
    )
    
    # Train
    trainer.train(
        epochs=100,
        img_size=640,
        batch_size=16
    )
    
    # Validate
    trainer.validate()
