import os
import cv2
from PIL import Image
import numpy as np
from tqdm import tqdm
import config

def validate_and_fix_images():
    """Check all images and remove/fix corrupted ones"""
    print("🔍 Validating and fixing image files...")
    
    corrupted_files = []
    fixed_count = 0
    removed_count = 0
    
    # Check all image directories
    dirs_to_check = [
        os.path.join(config.RAW_DATA_DIR, 'authentic'),
        os.path.join(config.RAW_DATA_DIR, 'counterfeit'),
        os.path.join(config.PROCESSED_DATA_DIR, 'train', 'authentic'),
        os.path.join(config.PROCESSED_DATA_DIR, 'train', 'counterfeit'),
        os.path.join(config.PROCESSED_DATA_DIR, 'validation', 'authentic'),
        os.path.join(config.PROCESSED_DATA_DIR, 'validation', 'counterfeit'),
        os.path.join(config.PROCESSED_DATA_DIR, 'test', 'authentic'),
        os.path.join(config.PROCESSED_DATA_DIR, 'test', 'counterfeit')
    ]
    
    for directory in dirs_to_check:
        if not os.path.exists(directory):
            continue
            
        print(f"\n📂 Checking directory: {directory}")
        
        image_files = [f for f in os.listdir(directory) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]
        
        for filename in tqdm(image_files, desc="Validating images"):
            filepath = os.path.join(directory, filename)
            
            try:
                # Try to open with PIL
                with Image.open(filepath) as img:
                    # Convert to RGB if needed
                    if img.mode != 'RGB':
                        img = img.convert('RGB')
                        img.save(filepath, 'JPEG', quality=95)
                        fixed_count += 1
                    
                    # Check if image is too small
                    if img.size[0] < 50 or img.size[1] < 50:
                        print(f"⚠️ Image too small, removing: {filename}")
                        os.remove(filepath)
                        removed_count += 1
                        continue
                        
                    # Verify image can be loaded by OpenCV too
                    cv_img = cv2.imread(filepath)
                    if cv_img is None:
                        raise Exception("OpenCV cannot read the image")
                        
            except Exception as e:
                print(f"❌ Corrupted image found: {filename} - {str(e)}")
                corrupted_files.append(filepath)
                
                # Try to fix the image
                try:
                    # Attempt to read and resave
                    cv_img = cv2.imread(filepath, cv2.IMREAD_COLOR)
                    if cv_img is not None:
                        cv2.imwrite(filepath, cv_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                        print(f"🔧 Fixed: {filename}")
                        fixed_count += 1
                    else:
                        # Remove corrupted file
                        os.remove(filepath)
                        print(f"🗑️ Removed: {filename}")
                        removed_count += 1
                except:
                    # Remove if can't be fixed
                    try:
                        os.remove(filepath)
                        print(f"🗑️ Removed: {filename}")
                        removed_count += 1
                    except:
                        pass
    
    print(f"\n✅ Image validation completed!")
    print(f"📊 Fixed: {fixed_count} images")
    print(f"📊 Removed: {removed_count} corrupted images")
    
    return len(corrupted_files) == 0

def check_data_balance():
    """Check if data is properly balanced"""
    print("\n📊 Checking data balance...")
    
    for split in ['train', 'validation', 'test']:
        split_dir = os.path.join(config.PROCESSED_DATA_DIR, split)
        if not os.path.exists(split_dir):
            continue
            
        authentic_count = len([f for f in os.listdir(os.path.join(split_dir, 'authentic'))
                              if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))])
        counterfeit_count = len([f for f in os.listdir(os.path.join(split_dir, 'counterfeit'))
                               if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))])
        
        total = authentic_count + counterfeit_count
        if total > 0:
            auth_percent = (authentic_count / total) * 100
            fake_percent = (counterfeit_count / total) * 100
            
            print(f"{split.upper()} SET:")
            print(f"  Authentic: {authentic_count} ({auth_percent:.1f}%)")
            print(f"  Counterfeit: {counterfeit_count} ({fake_percent:.1f}%)")
            print(f"  Total: {total}")
            
            # Check if severely imbalanced
            if abs(auth_percent - 50) > 20:
                print(f"  ⚠️ WARNING: Data imbalanced!")

def sample_images_for_inspection():
    """Create a sample of images for manual inspection"""
    print("\n🔍 Creating sample images for inspection...")
    
    sample_dir = "sample_inspection"
    os.makedirs(sample_dir, exist_ok=True)
    
    for class_name in ['authentic', 'counterfeit']:
        class_dir = os.path.join(config.PROCESSED_DATA_DIR, 'train', class_name)
        if not os.path.exists(class_dir):
            continue
            
        images = [f for f in os.listdir(class_dir) 
                 if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
        
        # Copy first 10 images for inspection
        for i, img_file in enumerate(images[:10]):
            src_path = os.path.join(class_dir, img_file)
            dst_path = os.path.join(sample_dir, f"{class_name}_{i+1}_{img_file}")
            
            try:
                import shutil
                shutil.copy2(src_path, dst_path)
            except Exception as e:
                print(f"Could not copy {img_file}: {e}")
    
    print(f"✅ Sample images saved to '{sample_dir}' folder")
    print("Please manually inspect these images to ensure they are:")
    print("1. Clear and readable")
    print("2. Properly labeled (authentic vs counterfeit)")
    print("3. Representative of your dataset")

if __name__ == "__main__":
    print("🧹 Data Cleanup and Validation Tool")
    print("=" * 50)
    
    # Step 1: Validate and fix images
    validate_and_fix_images()
    
    # Step 2: Check data balance
    check_data_balance()
    
    # Step 3: Create samples for inspection
    sample_images_for_inspection()
    
    print("\n🎯 Recommendations:")
    print("1. Check the sample images to ensure quality")
    print("2. Make sure authentic and counterfeit images are clearly different")
    print("3. Consider data augmentation if dataset is small")
    print("4. Re-run training after cleanup")