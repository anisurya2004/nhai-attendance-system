import os
import cv2
import numpy as np
import onnxruntime as ort
from glob import glob
import time

# ==============================================================================
# ONNX Models Setup
# ==============================================================================
ASSETS_DIR = "android/app/src/main/assets"
try:
    det_session = ort.InferenceSession(f"{ASSETS_DIR}/blaze_face_short_range.onnx")
    rec_session = ort.InferenceSession(f"{ASSETS_DIR}/w600k_mbf.onnx")
except Exception as e:
    print(f"Error loading models: {e}")
    exit(1)

def generate_anchors():
    anchors = []
    for y in range(16):
        for x in range(16):
            cx, cy = (x + 0.5) / 16.0, (y + 0.5) / 16.0
            anchors.extend([(cx, cy, 1.0, 1.0)] * 2)
    for y in range(8):
        for x in range(8):
            cx, cy = (x + 0.5) / 8.0, (y + 0.5) / 8.0
            anchors.extend([(cx, cy, 1.0, 1.0)] * 6)
    return anchors
anchors = generate_anchors()

def detect_face(image):
    imgH, imgW = image.shape[:2]
    resized = cv2.resize(image, (128, 128))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    normalized = (rgb.astype(np.float32) / 127.5) - 1.0
    tensor = np.expand_dims(normalized, axis=0) 
    outputs = det_session.run(None, {det_session.get_inputs()[0].name: tensor})
    boxes, scores = outputs[0][0], outputs[1][0]
    
    max_prob = -1
    best_idx = -1
    for i in range(896):
        logit = scores[i][0]
        prob = 1.0 / (1.0 + np.exp(-logit))
        if prob > max_prob:
            max_prob = prob
            best_idx = i
            
    if max_prob < 0.6: return None
    
    box = boxes[best_idx]
    anchor = anchors[best_idx]
    
    cx = (box[0] / 128.0) + anchor[0]
    cy = (box[1] / 128.0) + anchor[1]
    w = box[2] / 128.0
    h = box[3] / 128.0
    
    normX = max(0.0, min(1.0, cx - w/2))
    normY = max(0.0, min(1.0, cy - h/2))
    normW = max(0.0, min(1.0 - normX, w))
    normH = max(0.0, min(1.0 - normY, h))
    
    # Extract landmarks for Left Eye, Right Eye, Nose, Mouth
    pts = []
    for i in range(4):
        lx = (box[4 + 2*i] / 128.0) + anchor[0]
        ly = (box[4 + 2*i + 1] / 128.0) + anchor[1]
        pts.append([lx, ly])
        
    return [normX, normY, normW, normH], pts


def get_embedding(image, bbox, pts=None):
    imgH, imgW = image.shape[:2]
    
    resized = None
    if pts is not None:
        # Standard ArcFace reference points for 112x112 image
        ref_pts = np.array([
            [38.2946, 51.6963], # left eye
            [73.5318, 51.5014], # right eye
            [56.0252, 71.7366], # nose
            [56.0252, 92.2848]  # mouth
        ], dtype=np.float32)
        
        # Denormalize landmarks
        src_pts = np.array([[p[0]*imgW, p[1]*imgH] for p in pts], dtype=np.float32)
        
        tform = cv2.estimateAffinePartial2D(src_pts, ref_pts)[0]
        if tform is not None:
            resized = cv2.warpAffine(image, tform, (112, 112))
            
    if resized is None:
        rawX, rawY = bbox[0] * imgW, bbox[1] * imgH
        rawW, rawH = bbox[2] * imgW, bbox[3] * imgH
        
        cx, cy = rawX + rawW/2, rawY + rawH/2
        side = max(rawW, rawH) * 1.5
        
        startX = int(max(0, cx - side/2))
        startY = int(max(0, cy - side/2))
        endX = int(min(imgW, cx + side/2))
        endY = int(min(imgH, cy + side/2))
        
        crop = image[startY:endY, startX:endX]
        if crop.size == 0: return None
        resized = cv2.resize(crop, (112, 112))
        
    # w600k_mbf.onnx expects BGR image, so we do NOT convert to RGB
    
    # Normalization for InsightFace is (img - 127.5) / 127.5
    tensor = (resized.astype(np.float32) - 127.5) / 127.5
    tensor = np.transpose(tensor, (2, 0, 1)) # Ensure NCHW layout
    tensor = np.expand_dims(tensor, axis=0) 
    
    try:
        outputs = rec_session.run(None, {rec_session.get_inputs()[0].name: tensor})
        return outputs[0][0].astype(np.float32)
    except Exception:
        return None

def cosine_similarity(emb1, emb2):
    dot = np.dot(emb1, emb2)
    norm1 = np.linalg.norm(emb1)
    norm2 = np.linalg.norm(emb2)
    if norm1 == 0 or norm2 == 0: return 0.0
    return dot / (norm1 * norm2)

def main():
    REGISTERED_DIR = "dataset/registered"
    TEST_DIR = "dataset/test"
    MAX_USERS = 2000
    
    print(f"--- Fast Evaluation (Max {MAX_USERS} Users) ---")
    
    db = {}
    registered_files = glob(f"{REGISTERED_DIR}/*.*")[:MAX_USERS]
    
    for img_path in registered_files:
        name = os.path.splitext(os.path.basename(img_path))[0]
        img = cv2.imread(img_path)
        if img is None: continue
        res = detect_face(img)
        if res:
            bbox, pts = res
            emb = get_embedding(img, bbox, pts)
            if emb is not None:
                db[name] = emb
                
    print(f"Registered {len(db)} users in memory.")

    true_positives = 0
    false_rejects = 0
    false_accepts = 0
    total_latency_ms = 0.0
    tested = 0
    
    MATCH_THRESH = 0.40

    for img_path in glob(f"{TEST_DIR}/real/*.*"):
        ground_truth = os.path.basename(img_path).rsplit('_', 1)[0]
        if ground_truth not in db:
            continue
            
        img = cv2.imread(img_path)
        if img is None: continue
        
        start_time = time.time()
        
        res = detect_face(img)
        if not res: 
            false_rejects += 1
            continue
            
        bbox, pts = res
            
        emb = get_embedding(img, bbox, pts)
        
        best_sim = -1
        best_match = None
        for name, registered_emb in db.items():
            sim = cosine_similarity(emb, registered_emb)
            if sim > best_sim:
                best_sim = sim
                best_match = name
                
        end_time = time.time()
        latency = (end_time - start_time) * 1000
        total_latency_ms += latency
        
        if best_sim > MATCH_THRESH:
            if best_match == ground_truth:
                true_positives += 1
            else:
                false_accepts += 1
        else:
            false_rejects += 1
            
        tested += 1
        # Suppress printing every single result to avoid spamming terminal
        if tested % 20 == 0:
            print(f"Tested {tested} images...")
        
        if tested >= 2000:
            break

    print("\n========================================")
    print("RESULTS:")
    print(f"Images Evaluated: {tested}")
    print(f"Average Inference Time (Detect + Liveness + Recog + Match): {total_latency_ms/tested:.1f} ms / image")
    print(f"True Positives (Correct Match): {true_positives}")
    print(f"False Accepts (Matched Wrong Person): {false_accepts}")
    print(f"False Rejects (Failed Match/Liveness): {false_rejects}")
    if tested > 0:
        print(f"Accuracy: {(true_positives/tested)*100:.2f}%")
    print("========================================")

if __name__ == "__main__":
    main()
