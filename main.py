#!/usr/bin/env python3
"""
Main script to run the Medicine Authenticity Checker project
"""

import os
import sys
import argparse
from datetime import datetime

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

def print_banner():
    """Print project banner"""
    print("=" * 60)
    print("🏥 MEDICINE AUTHENTICITY CHECKER")
    print("=" * 60)
    print("AI-Powered Counterfeit Medicine Detection System")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

def setup_project():
    """Setup project directories and requirements"""
    print("\n📁 Setting up project structure...")
    
    # Import config to create directories
    import config
    print("✅ Project directories created!")
    
    # Check if data exists
    authentic_dir = os.path.join(config.RAW_DATA_DIR, 'authentic')
    counterfeit_dir = os.path.join(config.RAW_DATA_DIR, 'counterfeit')
    
    authentic_count = len([f for f in os.listdir(authentic_dir) 
                          if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))])
    counterfeit_count = len([f for f in os.listdir(counterfeit_dir) 
                            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))])
    
    print(f"📊 Found {authentic_count} authentic images")
    print(f"📊 Found {counterfeit_count} counterfeit images")
    
    if authentic_count == 0 or counterfeit_count == 0:
        print("\n⚠️ WARNING: No images found!")
        print("Please add medicine images to:")
        print(f"  - Authentic: {authentic_dir}")
        print(f"  - Counterfeit: {counterfeit_dir}")
        return False
    
    return True

def preprocess_data():
    """Preprocess and split data"""
    print("\n🔄 Preprocessing data...")
    from src.data_preprocessing import split_data, create_data_generators
    
    # Split data
    split_data()
    
    # Create and test generators
    train_gen, val_gen, test_gen = create_data_generators()
    
    print(f"✅ Data preprocessing completed!")
    print(f"   Training samples: {train_gen.samples}")
    print(f"   Validation samples: {val_gen.samples}")
    print(f"   Test samples: {test_gen.samples}")

def train_model(model_type='efficientnet'):
    """Train the model"""
    print(f"\n🚀 Starting model training with {model_type}...")
    from src.model_training import train_model as train
    
    model, history = train(model_type)
    print("✅ Model training completed!")
    return model

def evaluate_model():
    """Evaluate the latest model"""
    print("\n📊 Evaluating model...")
    from src.model_evaluation import evaluate_model
    
    # Find latest model
    import config
    model_files = [f for f in os.listdir(config.SAVED_MODELS_DIR) if f.endswith('.h5')]
    if not model_files:
        print("❌ No trained models found!")
        return
    
    latest_model = max(model_files, key=lambda x: os.path.getctime(os.path.join(config.SAVED_MODELS_DIR, x)))
    model_path = os.path.join(config.SAVED_MODELS_DIR, latest_model)
    
    results = evaluate_model(model_path)
    print("✅ Model evaluation completed!")

def run_web_app():
    """Run the web application"""
    print("\n🌐 Starting web application...")
    os.system("python web_app/app.py")

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="Medicine Authenticity Checker")
    parser.add_argument('--setup', action='store_true', help='Setup project')
    parser.add_argument('--preprocess', action='store_true', help='Preprocess data')
    parser.add_argument('--train', choices=['efficientnet', 'resnet'], help='Train model')
    parser.add_argument('--evaluate', action='store_true', help='Evaluate model')
    parser.add_argument('--webapp', action='store_true', help='Run web application')
    parser.add_argument('--full', action='store_true', help='Run full pipeline')
    
    args = parser.parse_args()
    
    print_banner()
    
    if args.setup or args.full:
        if not setup_project():
            return
    
    if args.preprocess or args.full:
        preprocess_data()
    
    if args.train or args.full:
        model_type = args.train if args.train else 'efficientnet'
        train_model(model_type)
    
    if args.evaluate or args.full:
        evaluate_model()
    
    if args.webapp or args.full:
        run_web_app()
    
    if not any(vars(args).values()):
        print("\n🤔 No action specified. Available options:")
        print("  --setup      : Setup project structure")
        print("  --preprocess : Preprocess and split data")
        print("  --train      : Train model (efficientnet/resnet)")
        print("  --evaluate   : Evaluate trained model")
        print("  --webapp     : Run web application")
        print("  --full       : Run complete pipeline")
        print("\nExample: python main.py --full")

if __name__ == "__main__":
    main()