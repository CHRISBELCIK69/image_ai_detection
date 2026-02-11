"""
Simple Flask API for hotel inventory detection
"""

from flask import Flask, request, jsonify
from hotel_detector import HotelInventoryDetector
from werkzeug.utils import secure_filename
import os

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = '../uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

# Initialize detector
detector = HotelInventoryDetector(
    model_path="../models/hotel-inventory-model/weights/best.pt"
)

@app.route('/detect', methods=['POST'])
def detect():
    """
    Endpoint to detect items in uploaded image
    
    POST /detect
    Form data:
        - image: Image file
        - room_number: Room number (optional)
    """
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
    
    file = request.files['image']
    room_number = request.form.get('room_number')
    
    # Save uploaded file
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)
    
    # Detect items
    results = detector.detect_items(filepath, room_number)
    
    return jsonify(results)

@app.route('/report/<room_number>', methods=['GET'])
def get_report(room_number):
    """Get inventory report for a room"""
    report = detector.get_inventory_report(room_number)
    return jsonify(report)

if __name__ == '__main__':
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    app.run(debug=True, host='0.0.0.0', port=5000)
