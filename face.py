#!/usr/bin/env python3
import torch
import cv2
import pickle
import os
import subprocess
import time
import signal
from facenet_pytorch import MTCNN, InceptionResnetV1
from PIL import Image
import torchvision.transforms as transforms
import torch.nn.functional as F

# ========================
# CONFIG
# ========================
DB_FILE = "face_db.pkl" 
THRESHOLD = 0.6  # Adjust based on testing
ABSENCE_FRAMES = 15
COOLDOWN = 10 

device = torch.device('cpu') # Pi runs on CPU

# ========================
# GLOBAL STATE
# ========================
speech_process = None
play_process = None
running = True

# ========================
# SIGNAL HANDLERS
# ========================
def signal_handler(sig, frame):
    global running
    print("\nShutting down...")
    running = False

signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)

# ========================
# SPEECH FUNCTIONS
# ========================
def speak(text):
    global speech_process, play_process
    
    if not running:
        return
    
    print(f"🔊 {text}")
    
    # Kill previous speech if it's still playing
    if play_process is not None:
        try:
            play_process.kill()
            play_process.wait(timeout=0.5)
        except:
            pass
    if speech_process is not None:
        try:
            speech_process.kill()
            speech_process.wait(timeout=0.5)
        except:
            pass
            
    try:
        # Generate speech
        speech_process = subprocess.Popen(
            ['espeak', '-a', '200', '-s', '165', text, '--stdout'],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL
        )
        
        # Using pw-play for Bookworm/USB
        play_process = subprocess.Popen(
            ['pw-play', '-'],
            stdin=speech_process.stdout,
            stderr=subprocess.DEVNULL
        )
        
        speech_process.stdout.close()
    except Exception as e:
        print(f"Speech error: {e}")

def cleanup_speech():
    """Stop all speech processes"""
    global speech_process, play_process
    try:
        if play_process is not None:
            play_process.kill()
            play_process.wait(timeout=0.5)
    except:
        pass
    try:
        if speech_process is not None:
            speech_process.kill()
            speech_process.wait(timeout=0.5)
    except:
        pass
    speech_process = None
    play_process = None

# ========================
# INITIALIZE MODELS
# ========================
print("Loading face recognition models...")
mtcnn = MTCNN(keep_all=True, device=device, post_process=False)
resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

preprocess = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

# ========================
# LOAD DATABASE
# ========================
if not os.path.exists(DB_FILE):
    print("Error: face_db.pkl not found")
    exit(1)

with open(DB_FILE, "rb") as f:
    face_db = pickle.load(f)

print(f"Loaded {len(face_db)} people from database")

# ========================
# MAIN LOOP
# ========================
def main():
    global running
    
    # Clean up hanging audio from previous sessions
    os.system("killall -9 pw-play espeak 2>/dev/null")
    time.sleep(0.3)
    
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320) # Lower resolution for Pi speed
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
    
    if not cap.isOpened():
        print("Camera error")
        speak("Camera not available")
        exit(1)
    
    person_present = {}
    absence_counter = {}
    last_speak_time = {}

    speak("Face recognition active")

    try:
        while running:
            ret, frame = cap.read()
            if not ret: 
                continue

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            
            boxes, probs = mtcnn.detect(pil_img)
            detected_this_frame = set()

            if boxes is not None:
                for box, prob in zip(boxes, probs):
                    if not running:
                        break
                        
                    if prob < 0.9: 
                        continue
                    
                    # Process face
                    face = pil_img.crop(box)
                    face_tensor = preprocess(face).unsqueeze(0).to(device)
                    
                    with torch.no_grad():
                        emb = resnet(face_tensor)

                    # Match
                    best_name = "Unknown"
                    max_sim = 0
                    for name, known_embs in face_db.items():
                        for k_emb in known_embs:
                            sim = F.cosine_similarity(emb, k_emb.to(device)).item()
                            if sim > max_sim:
                                max_sim = sim
                                best_name = name
                    
                    if max_sim > THRESHOLD:
                        detected_this_frame.add(best_name)

            # Logic for Announcements
            for name in face_db.keys():
                if not running:
                    break
                    
                if name in detected_this_frame:
                    absence_counter[name] = 0
                    now = time.time()
                    
                    # Speak if new or cooldown passed
                    if not person_present.get(name, False):
                        if now - last_speak_time.get(name, 0) > COOLDOWN:
                            speak(f"Hello {name}")
                            last_speak_time[name] = now
                        person_present[name] = True
                else:
                    # Increment absence if not seen
                    if person_present.get(name, False):
                        absence_counter[name] = absence_counter.get(name, 0) + 1
                        if absence_counter[name] > ABSENCE_FRAMES:
                            person_present[name] = False
                            print(f"Left: {name}")

            time.sleep(0.05)

    except Exception as e:
        print(f"Error: {e}")
    finally:
        print("\nCleaning up...")
        cleanup_speech()
        cap.release()
        print("Face recognition stopped")

if __name__ == "__main__":
    main()
