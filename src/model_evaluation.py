import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import os
import config
from src.data_preprocessing import create_data_generators

def load_model(model_path):
    """Load a trained model"""
    print(f"📂 Loading model from {model_path}")
    model = tf.keras.models.load_model(model_path)
    print("✅ Model loaded successfully!")
    return model

def evaluate_model(model_path=None, model=None):
    """Comprehensive model evaluation"""
    if model is None and model_path is None:
        raise ValueError("Either model_path or model must be provided")
    
    if model is None:
        model = load_model(model_path)
    
    # Create data generators
    _, _, test_gen = create_data_generators()
    
    print("📊 Starting model evaluation...")
    
    # Get predictions
    predictions = model.predict(test_gen, verbose=1)
    predicted_classes = (predictions > 0.5).astype(int)
    
    # Get true labels
    true_labels = test_gen.classes
    
    # Calculate metrics
    test_loss, test_accuracy, test_precision, test_recall = model.evaluate(test_gen, verbose=0)
    f1_score = 2 * (test_precision * test_recall) / (test_precision + test_recall)
    
    print(f"\n📈 Model Performance:")
    print(f"Accuracy: {test_accuracy:.4f}")
    print(f"Precision: {test_precision:.4f}")
    print(f"Recall: {test_recall:.4f}")
    print(f"F1-Score: {f1_score:.4f}")
    
    # Classification report
    print(f"\n📋 Classification Report:")
    class_names = ['Authentic', 'Counterfeit']
    print(classification_report(true_labels, predicted_classes, target_names=class_names))
    
    # Confusion Matrix
    cm = confusion_matrix(true_labels, predicted_classes)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.show()
    
    # ROC Curve
    fpr, tpr, thresholds = roc_curve(true_labels, predictions)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.show()
    
    return {
        'accuracy': test_accuracy,
        'precision': test_precision,
        'recall': test_recall,
        'f1_score': f1_score,
        'roc_auc': roc_auc,
        'confusion_matrix': cm
    }

def predict_single_image(model, image_path):
    """Predict authenticity of a single image"""
    from src.data_preprocessing import preprocess_single_image
    
    # Preprocess image
    img = preprocess_single_image(image_path)
    if img is None:
        return None, None
    
    # Add batch dimension
    img = np.expand_dims(img, axis=0)
    
    # Make prediction
    prediction = model.predict(img, verbose=0)[0][0]
    
    # Convert to class and confidence
    if prediction > 0.5:
        predicted_class = "Counterfeit"
        confidence = prediction * 100
    else:
        predicted_class = "Authentic"
        confidence = (1 - prediction) * 100
    
    return predicted_class, confidence

if __name__ == "__main__":
    # Find the latest model
    model_files = [f for f in os.listdir(config.SAVED_MODELS_DIR) if f.endswith('.h5')]
    if not model_files:
        print("❌ No trained models found!")
        exit(1)
    
    latest_model = max(model_files, key=lambda x: os.path.getctime(os.path.join(config.SAVED_MODELS_DIR, x)))
    model_path = os.path.join(config.SAVED_MODELS_DIR, latest_model)
    
    print(f"🔍 Evaluating model: {latest_model}")
    evaluate_model(model_path)