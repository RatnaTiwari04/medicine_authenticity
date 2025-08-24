import os
import cv2
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
import shutil
from tqdm import tqdm
import config

def create_directories():
    """Create necessary directories for processed data"""
    directories = [
        os.path.join(config.PROCESSED_DATA_DIR, 'train', 'authentic'),
        os.path.join(config.PROCESSED_DATA_DIR, 'train', 'counterfeit'),
        os.path.join(config.PROCESSED_DATA_DIR, 'validation', 'authentic'),
        os.path.join(config.PROCESSED_DATA_DIR, 'validation', 'counterfeit'),
        os.path.join(config.PROCESSED_DATA_DIR, 'test', 'authentic'),
        os.path.join(config.PROCESSED_DATA_DIR, 'test', 'counterfeit')
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    
    print("Directories created successfully!")

def preprocess_single_image(image_path, target_size=(224, 224)):
    """Preprocess a single image"""
    try:
        # Read image
        img = cv2.imread(image_path)
        if img is None:
            print(f"❌ Could not read image: {image_path}")
            return None
        
        # Convert BGR to RGB (OpenCV uses BGR, but we need RGB)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Resize image
        img = cv2.resize(img, target_size)
        
        # Normalize pixel values to [0, 1]
        img = img.astype(np.float32) / 255.0
        
        return img
    
    except Exception as e:
        print(f"Error processing image {image_path}: {str(e)}")
        return None

def split_data():
    """Split data into train, validation, and test sets"""
    print("Starting data splitting...")
    
    create_directories()
    
    for class_name in config.CLASS_NAMES:
        source_dir = os.path.join(config.RAW_DATA_DIR, class_name)
        
        if not os.path.exists(source_dir):
            print(f"Directory not found: {source_dir}")
            continue
        
        # Get all image files
        image_files = []
        for file in os.listdir(source_dir):
            if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                image_files.append(file)
        
        if len(image_files) == 0:
            print(f"No images found in {source_dir}")
            continue
        
        print(f"Found {len(image_files)} images for class '{class_name}'")
        
        # Split data: 70% train, 15% validation, 15% test
        train_files, temp_files = train_test_split(image_files, test_size=0.3, random_state=42)
        val_files, test_files = train_test_split(temp_files, test_size=0.5, random_state=42)
        
        # Copy files to respective directories
        datasets = {
            'train': train_files,
            'validation': val_files,
            'test': test_files
        }
        
        for dataset_type, files in datasets.items():
            target_dir = os.path.join(config.PROCESSED_DATA_DIR, dataset_type, class_name)
            
            print(f"📁 Copying {len(files)} images to {dataset_type}/{class_name}")
            
            for file in tqdm(files, desc=f"Copying {dataset_type} {class_name}"):
                source_path = os.path.join(source_dir, file)
                target_path = os.path.join(target_dir, file)
                shutil.copy2(source_path, target_path)
    
    print("Data splitting completed!")

def create_data_generators():
    """Create data generators for training"""
    print("Creating data generators...")
    
    # Data augmentation for training set
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        fill_mode='nearest'
    )
    
    # Only rescaling for validation and test sets
    val_test_datagen = ImageDataGenerator(rescale=1./255)
    
    # Create generators
    train_generator = train_datagen.flow_from_directory(
        os.path.join(config.PROCESSED_DATA_DIR, 'train'),
        target_size=(config.IMG_HEIGHT, config.IMG_WIDTH),
        batch_size=config.BATCH_SIZE,
        class_mode='binary',
        shuffle=True
    )
    
    validation_generator = val_test_datagen.flow_from_directory(
        os.path.join(config.PROCESSED_DATA_DIR, 'validation'),
        target_size=(config.IMG_HEIGHT, config.IMG_WIDTH),
        batch_size=config.BATCH_SIZE,
        class_mode='binary',
        shuffle=False
    )
    
    test_generator = val_test_datagen.flow_from_directory(
        os.path.join(config.PROCESSED_DATA_DIR, 'test'),
        target_size=(config.IMG_HEIGHT, config.IMG_WIDTH),
        batch_size=config.BATCH_SIZE,
        class_mode='binary',
        shuffle=False
    )
    
    print("Data generators created successfully!")
    
    return train_generator, validation_generator, test_generator

if __name__ == "__main__":
    # Run data preprocessing
    split_data()
    train_gen, val_gen, test_gen = create_data_generators()
    
    print(f" Training samples: {train_gen.samples}")
    print(f" Validation samples: {val_gen.samples}")
    print(f" Test samples: {test_gen.samples}")