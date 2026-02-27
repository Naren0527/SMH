import tensorflow as tf
import numpy as np
import json
import os
import io
from PIL import Image

# Global variables to cache the model and class mapping
_disease_model = None
_class_mapping = None

def load_resources():
    """
    Loads the TensorFlow model and class indices if not already loaded.
    This ensures single-load caching for performance.
    """
    global _disease_model, _class_mapping
    
    # Paths based on the project structure (models folder is at root)
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(base_dir, 'models', 'disease_model.keras')
    class_indices_path = os.path.join(base_dir, 'models', 'class_indices.json')
    
    if _disease_model is None:
        try:
            print(f"Loading model from {model_path}...")
            _disease_model = tf.keras.models.load_model(model_path)
            print("Model loaded successfully.")
        except Exception as e:
            print(f"Error loading model: {e}")
            raise
            
    if _class_mapping is None:
        try:
            print(f"Loading class indices from {class_indices_path}...")
            with open(class_indices_path, 'r') as f:
                _class_mapping = json.load(f)
            
            # Ensure the mapping is index (int/string) -> class name
            # Handle reverse mapping if the json is built as name -> index
            if isinstance(next(iter(_class_mapping.values())), int):
                _class_mapping = {str(v): k for k, v in _class_mapping.items()}
                
            print("Class indices loaded successfully.")
        except Exception as e:
            print(f"Error loading class mapping: {e}")
            raise

def preprocess_image(image_bytes):
    """
    Prepares the raw image bytes for model prediction.
    Resizes to 224x224 and normalizes.
    """
    # Open image using PIL
    image = Image.open(io.BytesIO(image_bytes))
    
    # Convert to RGB if it's RGBA or grayscale
    if image.mode != "RGB":
        image = image.convert("RGB")
        
    # Resize exactly as the model expects (224x224 typically for MobileNet/ResNet)
    image = image.resize((224, 224))
    
    # Convert to numpy array
    img_array = np.array(image)
    
    # Add batch dimension and normalize (adjust normalization if your specific model uses different scaling like /127.5 - 1)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0  
    
    return img_array

def get_disease_prediction(image_bytes):
    """
    Main prediction logic utilizing the cached model.
    """
    # Ensure resources are loaded
    load_resources()
    
    # 1. Preprocess
    img_array = preprocess_image(image_bytes)
    
    # 2. Predict
    predictions = _disease_model.predict(img_array)[0] # First item in batch
    
    # 3. Process results
    # Get top 3 indices
    top_3_indices = np.argsort(predictions)[-3:][::-1]
    
    top_predictions = []
    
    for idx in top_3_indices:
        class_name = _class_mapping.get(str(idx), f"Class {idx}")
        # Format name from things like "Tomato___Early_blight" to "Tomato - Early Blight"
        disease_name = class_name.replace("___", " - ").replace("_", " ")
        # Convert to 0-1 scale decimal instead of 0-100 percentage
        confidence = float(predictions[idx])
        
        # We append a dictionary for the frontend
        top_predictions.append({
            "name": disease_name,
            "raw_name": class_name,
            "probability": confidence
        })
        
    # Primary prediction
    primary = top_predictions[0]
    
    response = {
        "disease": primary["raw_name"],
        "confidence": primary["probability"]
    }
    
    return response

# On import, we can proactively load resources or wait for the first request
# We'll let the first request load it to speed up initial bind, but typically
# you might want to call load_resources() here for heavy models to delay startup instead of the first user.
# load_resources() 
