import os

# Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
SAVED_MODELS_DIR = os.path.join(MODEL_DIR, 'saved_models')

# Model parameters
IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 0.001

# Class names
CLASS_NAMES = ['authentic', 'counterfeit']

# Create directories if they don't exist
for directory in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODEL_DIR, SAVED_MODELS_DIR]:
    os.makedirs(directory, exist_ok=True)
    
# Subdirectories for raw data
for class_name in CLASS_NAMES:
    os.makedirs(os.path.join(RAW_DATA_DIR, class_name), exist_ok=True)

# Subdirectories for processed data
for split in ['train', 'validation', 'test']:
    for class_name in CLASS_NAMES:
        os.makedirs(os.path.join(PROCESSED_DATA_DIR, split, class_name), exist_ok=True)