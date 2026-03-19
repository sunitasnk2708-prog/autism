
# main.py — TRAIN & SAVE MODEL
import os
import cv2
import io
import numpy as np
import joblib
import requests
import zipfile
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import mediapipe as mp

# Configuration
DATASET_URL = 'https://github.com/Abhirambs-08/05_Early-Prediction-of-Autism-Disorder/archive/refs/heads/main.zip'
ZIP_PATH = "dataset.zip"
MODEL_PATH = "autism_model.pkl"

def download_dataset():
    if os.path.exists(ZIP_PATH):
        print(f"✅ Dataset already exists at {ZIP_PATH}")
        return

    print(f"📥 Downloading dataset from {DATASET_URL}...")
    response = requests.get(DATASET_URL, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    block_size = 1024
    
    with open(ZIP_PATH, 'wb') as file:
        for data in response.iter_content(block_size):
            file.write(data)
    print("✅ Download complete.")

def load_images():
    images = {}
    print("📂 Extracting images from zip...")
    with zipfile.ZipFile(ZIP_PATH) as zfile:
        file_list = [f for f in zfile.namelist() if f.startswith('05_Early-Prediction-of-Autism-Disorder-main/AutismDataset/')]
        for file in file_list:
            if file.endswith('.jpg') or file.endswith('.png'):
                with zfile.open(file) as imagefile:
                    images[file] = imagefile.read()
    print(f"✅ Loaded {len(images)} images.")
    return images

def process_images(images):
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5
    )

    landmarks_data = []
    print("⚙️ Processing images for landmarks...")
    
    # Simple progress indicator
    count = 0
    total = len(images)
    
    for path, bytes_data in images.items():
        count += 1
        if count % 100 == 0:
            print(f"   Processed {count}/{total}...", end='\r')
            
        np_arr = np.frombuffer(bytes_data, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if img is None:
            continue
        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        result = face_mesh.process(rgb_img)
        
        if not result.multi_face_landmarks:
            continue
            
        face_landmarks = result.multi_face_landmarks[0]
        # Store flattened array immediately
        landmarks = [(lm.x, lm.y, lm.z) for lm in face_landmarks.landmark]
        flat_landmarks = np.array(landmarks).flatten()
        landmarks_data.append({'file_path': path, 'features': flat_landmarks})

    print(f"\n📊 Total usable images: {len(landmarks_data)}")
    return landmarks_data

def get_label(path):
    # Robust label extraction
    if '/Autistic/' in path:
        return 1
    elif '/Non_Autistic/' in path:
        return 0
    elif 'Autistic' in path: # Fallback
        return 1
    elif 'Non_Autistic' in path: # Fallback
        return 0
    return None

def train():
    download_dataset()
    images = load_images()
    data = process_images(images)
    
    features = []
    labels = []
    
    for item in data:
        label = get_label(item['file_path'])
        if label is not None:
            features.append(item['features'])
            labels.append(label)
            
    features = np.array(features)
    labels = np.array(labels)
    
    print("✅ Features shape:", features.shape)
    print("✅ Labels shape:", labels.shape)
    print(f"✅ Class Distribution: Non-Autistic (0): {np.sum(labels==0)}, Autistic (1): {np.sum(labels==1)}")
    
    if len(features) == 0:
        print("❌ No valid data found!")
        return

    # Train
    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    
    y_pred = clf.predict(X_test)
    print("\n📈 Classification Report:")
    print(classification_report(y_test, y_pred))
    print(f"✅ Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    
    joblib.dump(clf, MODEL_PATH)
    print(f"💾 Model saved as {MODEL_PATH}")

if __name__ == "__main__":
    train()