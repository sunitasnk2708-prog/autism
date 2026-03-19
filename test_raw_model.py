import os
import cv2
import numpy as np
import joblib
import mediapipe as mp

# Init
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5
)

def test_raw():
    model_path = "autism_model.pkl"
    try:
        clf = joblib.load(model_path)
        print(f"✅ Loaded model: {model_path}")
        print(f"   Shape: {clf.n_features_in_}")
    except:
        print("❌ Could not load model.")
        return

    upload_dir = "static/uploads"
    files = [f for f in os.listdir(upload_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
    files = sorted(files, key=lambda x: os.path.getmtime(os.path.join(upload_dir, x)), reverse=True)[:5]
    
    print(f"\n🔍 Testing last {len(files)} uploaded images:\n")
    
    for filename in files:
        path = os.path.join(upload_dir, filename)
        img = cv2.imread(path)
        if img is None: continue
        
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        result = face_mesh.process(rgb)
        
        if not result.multi_face_landmarks:
            print(f"❌ {filename}: No face detected.")
            continue
            
        face_landmarks = result.multi_face_landmarks[0]
        landmarks = [(lm.x, lm.y, lm.z) for lm in face_landmarks.landmark]
        flat = np.array(landmarks).flatten().reshape(1, -1)
        
        # Padding logic check
        if flat.shape[1] != clf.n_features_in_:
             # Replicate padding logic from app.py
             expected = clf.n_features_in_
             curr = flat.shape[1]
             if curr < expected:
                 flat = np.pad(flat, ((0, 0), (0, expected - curr)), 'constant')
             elif curr > expected:
                 flat = flat[:, :expected]
        
        pred = clf.predict(flat)[0]
        prob = clf.predict_proba(flat)[0]
        
        label = "Autistic" if pred == 1 else "Non-Autistic"
        print(f"📄 {filename}")
        print(f"   -> Raw Prediction: {label}")
        print(f"   -> Probabilities: {prob}")
        print("-" * 30)

if __name__ == "__main__":
    test_raw()
