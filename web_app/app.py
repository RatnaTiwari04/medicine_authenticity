from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
import tensorflow as tf
import cv2
import numpy as np
import os
import sys
from datetime import datetime

# Add parent directory to path to import our modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.model_evaluation import predict_single_image

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Configuration
UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp'}

# Ensure upload folder exists
os.makedirs(os.path.join(app.static_folder, 'uploads'), exist_ok=True)

# Load model once when app starts
MODEL = None

def load_latest_model():
    """Load the latest trained model"""
    global MODEL
    try:
        model_files = [f for f in os.listdir(config.SAVED_MODELS_DIR) if f.endswith('.h5')]
        if not model_files:
            print("❌ No trained models found!")
            return None
        
        latest_model = max(model_files, key=lambda x: os.path.getctime(os.path.join(config.SAVED_MODELS_DIR, x)))
        model_path = os.path.join(config.SAVED_MODELS_DIR, latest_model)
        
        print(f"📂 Loading model: {latest_model}")
        MODEL = tf.keras.models.load_model(model_path)
        print("✅ Model loaded successfully!")
        return MODEL
    except Exception as e:
        print(f"❌ Error loading model: {str(e)}")
        return None

def allowed_file(filename):
    """Check if file has allowed extension"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image_for_prediction(image_path):
    """Preprocess image for prediction"""
    try:
        img = cv2.imread(image_path)
        if img is None:
            return None
        
        # Convert BGR to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Resize to model input size
        img = cv2.resize(img, (config.IMG_WIDTH, config.IMG_HEIGHT))
        
        # Normalize
        img = img.astype(np.float32) / 255.0
        
        # Add batch dimension
        img = np.expand_dims(img, axis=0)
        
        return img
    except Exception as e:
        print(f"❌ Error preprocessing image: {str(e)}")
        return None

def predict_authenticity(image_path):
    """Predict medicine authenticity"""
    global MODEL
    
    if MODEL is None:
        return None, None, "Model not loaded"
    
    try:
        # Preprocess image
        img = preprocess_image_for_prediction(image_path)
        if img is None:
            return None, None, "Could not process image"
        
        # Make prediction
        prediction = MODEL.predict(img, verbose=0)[0][0]
        
        # Convert to result and confidence
        if prediction > 0.5:
            result = "Counterfeit"
            confidence = float(prediction * 100)
        else:
            result = "Authentic"
            confidence = float((1 - prediction) * 100)
        
        return result, round(confidence, 2), None
    
    except Exception as e:
        return None, None, f"Prediction error: {str(e)}"

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle image upload and prediction"""
    try:
        # Check if file was uploaded
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'})
        
        file = request.files['file']
        
        # Check if file was selected
        if file.filename == '':
            return jsonify({'error': 'No file selected'})
        
        # Check if file is allowed
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Please upload JPEG, PNG, or BMP files.'})
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_")
        filename = timestamp + filename
        filepath = os.path.join(app.static_folder, 'uploads', filename)
        file.save(filepath)
        
        # Make prediction
        result, confidence, error = predict_authenticity(filepath)
        
        # Clean up uploaded file
        try:
            os.remove(filepath)
        except:
            pass
        
        if error:
            return jsonify({'error': error})
        
        return jsonify({
            'result': result,
            'confidence': confidence
        })
    
    except Exception as e:
        return jsonify({'error': f'Server error: {str(e)}'})

@app.route('/health')
def health():
    """Health check endpoint"""
    model_status = "loaded" if MODEL is not None else "not loaded"
    return jsonify({
        'status': 'healthy',
        'model_status': model_status,
        'timestamp': datetime.now().isoformat()
    })

if __name__ == '__main__':
    print("🚀 Starting Medicine Authenticity Checker Web App...")
    
    # Load model
    MODEL = load_latest_model()
    
    if MODEL is None:
        print("⚠️ Warning: No model loaded. Please train a model first.")
        print("Run: python src/model_training.py")
    else:
        print("✅ Model loaded successfully!")
    
    # Start Flask app
    print("🌐 Starting Flask server...")
    print("📱 Open your browser and go to: http://localhost:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)