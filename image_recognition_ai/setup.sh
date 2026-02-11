#!/bin/bash

echo "Setting up Hotel Inventory Detection System..."

# Create directories
mkdir -p data/raw-images dataset models logs uploads output test-images

# Install dependencies
pip install ultralytics opencv-python pillow flask --break-system-packages

# Download base YOLO model
python3 -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"

echo "Setup complete!"
echo ""
echo "Next steps:"
echo "1. Add images to data/raw-images/"
echo "2. Label them using Roboflow"
echo "3. Download dataset to dataset/"
echo "4. Run: python3 scripts/train_model.py"
