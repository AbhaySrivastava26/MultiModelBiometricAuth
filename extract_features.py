import cv2
import numpy as np
from skimage.feature import local_binary_pattern
import os
from pathlib import Path
import json
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')
FINGERPRINT_PATH = "datasets/SOCOFing/Real"
IRIS_PATH = "datasets/MMU_Iris"
FACE_PATH = "datasets/Face_Images/Images"
OUTPUT_DIR = "extracted_features"
os.makedirs(OUTPUT_DIR, exist_ok=True)
# LGP (Local Gradient Pattern) Extraction

def extract_lgp(image):
    
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    
    # Calculate gradients
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    
    # Gradient magnitude
    magnitude = np.sqrt(gx**2 + gy**2)
    
    # Apply LBP on gradient
    lgp = local_binary_pattern(magnitude, P=8, R=1, method='uniform')
    
    # Create histogram
    hist, _ = np.histogram(lgp.ravel(), bins=59, range=(0, 59))
    hist = hist.astype("float")
    hist /= (hist.sum() + 1e-7)
    
    return hist

# LWP (Local Weber Pattern) Extraction

def extract_lwp(image):
   
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    
    gray = gray.astype(float) + 1e-7
    rows, cols = gray.shape
    lwp_image = np.zeros((rows-2, cols-2))
    
    for i in range(1, rows-1):
        for j in range(1, cols-1):
            center = gray[i, j]
            
            neighbors = [
                gray[i-1, j-1], gray[i-1, j], gray[i-1, j+1],
                gray[i, j-1],                 gray[i, j+1],
                gray[i+1, j-1], gray[i+1, j], gray[i+1, j+1]
            ]
            
            binary = [1 if (n - center) / center > 0 else 0 for n in neighbors]
            decimal_value = sum([bit * (2**idx) for idx, bit in enumerate(binary)])
            lwp_image[i-1, j-1] = decimal_value
    
    hist, _ = np.histogram(lwp_image.ravel(), bins=256, range=(0, 256))
    hist = hist.astype("float")
    hist /= (hist.sum() + 1e-7)
    
    return hist


# Parse Fingerprint Filename

def parse_fingerprint_filename(filename):
    
    parts = filename.split('__')
    if len(parts) > 0:
        user_id = parts[0].zfill(3)  # Pad to 3 digits: 1 -> 001
        return user_id
    return None


# Load SOCOFing Fingerprints

def load_fingerprints():
    
    print("\n Loading Fingerprints from SOCOFing...")
    
    fingerprint_dict = {}
    real_path = Path(FINGERPRINT_PATH)
    
    if not real_path.exists():
        print(f" Fingerprint path not found: {FINGERPRINT_PATH}")
        return fingerprint_dict
    
    files = list(real_path.glob("*.BMP"))
    print(f"   Found {len(files)} fingerprint files")
    
    for file_path in tqdm(files, desc="Processing fingerprints"):
        user_id = parse_fingerprint_filename(file_path.name)
        if user_id:
            if user_id not in fingerprint_dict:
                fingerprint_dict[user_id] = []
            fingerprint_dict[user_id].append(str(file_path))
    
    print(f" Loaded fingerprints for {len(fingerprint_dict)} users")
    return fingerprint_dict


# Load MMU Iris Images

def load_iris_images():
    print("\n Loading Iris Images from MMU...")
    
    iris_dict = {}
    iris_path = Path(IRIS_PATH)
    
    if not iris_path.exists():
        print(f" Iris path not found: {IRIS_PATH}")
        return iris_dict
    
    folders = [d for d in iris_path.iterdir() if d.is_dir()]
    print(f"   Found {len(folders)} iris folders")
    
    for folder in tqdm(folders, desc="Processing iris"):
        user_id = folder.name.zfill(3)  # Pad to 3 digits
        
        left_folder = folder / "left"
        right_folder = folder / "right"
        
        iris_images = []
        
        if left_folder.exists():
            left_images = [f for f in left_folder.glob("*.bmp") if not f.name.startswith('.')]
            iris_images.extend([str(img) for img in left_images])
        
        if right_folder.exists():
            right_images = [f for f in right_folder.glob("*.bmp") if not f.name.startswith('.')]
            iris_images.extend([str(img) for img in right_images])
        
        if iris_images:
            iris_dict[user_id] = iris_images
    
    print(f" Loaded iris images for {len(iris_dict)} users")
    return iris_dict

# Load Chicago Face Database
def load_face_images():
    print("\n Loading Face Images from CFD...")
    
    face_dict = {}
    face_path = Path(FACE_PATH)
    
    if not face_path.exists():
        print(f" Face path not found: {FACE_PATH}")
        return face_dict
    
    cfd_dirs = ['CFD', 'CFD-INDIA', 'CFD-MR']
    
    user_count = 0
    for cfd_dir in cfd_dirs:
        cfd_path = face_path / cfd_dir
        if not cfd_path.exists():
            continue
        
        folders = [d for d in cfd_path.iterdir() if d.is_dir()]
        
        for folder in tqdm(folders, desc=f"Processing {cfd_dir}"):
            images = [f for f in folder.glob("*") if f.suffix.lower() in ['.jpg', '.jpeg', '.png'] and not f.name.startswith('.')]
            
            if images:
                user_id = f"{cfd_dir}_{folder.name}"  # e.g., CFD_AFD-200
                face_dict[user_id] = [str(img) for img in images]
                user_count += 1
    
    print(f" Loaded face images for {user_count} users")
    return face_dict

# Match Users Across All Datasets
def match_users(fingerprint_dict, iris_dict, face_dict):
  
    print("\n Matching users across datasets...")
    
    # Get counts
    fp_users = list(fingerprint_dict.keys())[:458]  # Limit to iris count
    iris_users = list(iris_dict.keys())
    face_users = list(face_dict.keys())
    
    # Create matched user list (minimum available)
    max_users = min(len(fp_users), len(iris_users), len(face_users))
    
    matched_users = []
    for i in range(max_users):
        matched_users.append({
            'user_id': f"USER_{str(i+1).zfill(3)}",
            'fingerprint': fingerprint_dict[fp_users[i]][0],  # Take first image
            'iris': iris_dict[iris_users[i]][0],               # Take first image
            'face': face_dict[face_users[i]][0]                # Take first image
        })
    
    print(f" Matched {len(matched_users)} users across all datasets")
    return matched_users

# Extract Features for All Users
def extract_all_features(matched_users):
    """Extract LGP and LWP features for all users"""
    print("\n🔬 Extracting features...")
    
    all_features = []
    all_labels = []
    failed_users = []
    
    for user in tqdm(matched_users, desc="Extracting features"):
        try:
            face_img = cv2.imread(user['face'])
            finger_img = cv2.imread(user['fingerprint'])
            iris_img = cv2.imread(user['iris'])
            
            if face_img is None or finger_img is None or iris_img is None:
                failed_users.append(user['user_id'])
                continue
            
            face_img = cv2.resize(face_img, (128, 128))
            finger_img = cv2.resize(finger_img, (128, 128))
            iris_img = cv2.resize(iris_img, (128, 128))
            
            face_lgp = extract_lgp(face_img)
            face_lwp = extract_lwp(face_img)
            
            finger_lgp = extract_lgp(finger_img)
            finger_lwp = extract_lwp(finger_img)
            
            iris_lgp = extract_lgp(iris_img)
            iris_lwp = extract_lwp(iris_img)
            
            combined = np.concatenate([
                face_lgp, face_lwp,
                finger_lgp, finger_lwp,
                iris_lgp, iris_lwp
            ])
            
            all_features.append(combined)
            all_labels.append(user['user_id'])
            
        except Exception as e:
            print(f" Error processing {user['user_id']}: {e}")
            failed_users.append(user['user_id'])
            continue
    
    all_features = np.array(all_features)
    all_labels = np.array(all_labels)
    
    print(f"\n Successfully extracted features for {len(all_labels)} users")
    print(f" Failed: {len(failed_users)} users")
    print(f" Feature vector size: {all_features.shape[1]} dimensions")
    
    return all_features, all_labels, failed_users

# Save Features
def save_features(features, labels, failed_users):
    """Save extracted features to disk"""
    print("\n Saving features...")
    
    np.save(f'{OUTPUT_DIR}/features.npy', features)
    np.save(f'{OUTPUT_DIR}/labels.npy', labels)
    
    # Save metadata
    metadata = {
        'total_users': len(labels),
        'failed_users': failed_users,
        'feature_dimensions': features.shape[1],
        'datasets': {
            'fingerprint': 'SOCOFing Real',
            'iris': 'MMU Iris',
            'face': 'Chicago Face Database'
        }
    }
    
    with open(f'{OUTPUT_DIR}/metadata.json', 'w') as f:
        json.dump(metadata, f, indent=4)
    
    print(f" Features saved to '{OUTPUT_DIR}/' folder")
    print(f"   - features.npy: {features.shape}")
    print(f"   - labels.npy: {labels.shape}")
    print(f"   - metadata.json")

# MAIN PIPELINE
def main():
    print("="*60)
    print(" MULTIMODAL BIOMETRIC FEATURE EXTRACTION")
    print("="*60)
    
    fingerprint_dict = load_fingerprints()
    iris_dict = load_iris_images()
    face_dict = load_face_images()
    
    if not fingerprint_dict or not iris_dict or not face_dict:
        print("\n Error: One or more datasets could not be loaded!")
        print("Please check your paths in the configuration section.")
        return
    
    # Step 2: Match users
    matched_users = match_users(fingerprint_dict, iris_dict, face_dict)
    
    if not matched_users:
        print("\n Error: No users could be matched!")
        return
    
    # Step 3: Extract features
    features, labels, failed_users = extract_all_features(matched_users)
    
    if len(features) == 0:
        print("\n Error: No features extracted!")
        return
    
    # Step 4: Save features
    save_features(features, labels, failed_users)
    
    print("\n" + "="*60)
    print("🎉 FEATURE EXTRACTION COMPLETE!")
    print("="*60)
    print(f"\n Summary:")
    print(f"   Total users processed: {len(labels)}")
    print(f"   Feature dimensions: {features.shape[1]}")
    print(f"   Success rate: {len(labels)/(len(labels)+len(failed_users))*100:.1f}%")
    print(f"\n Next step: Run 'train_model.py' to train the classifier!")

if __name__ == "__main__":
    main()