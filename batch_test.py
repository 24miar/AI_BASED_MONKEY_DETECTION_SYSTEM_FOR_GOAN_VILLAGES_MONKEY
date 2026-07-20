import numpy as np
import librosa
import ai_edge_litert.interpreter as tflite
import os
import glob

# 1. SETUP - EXACT PATHS TO YOUR FOLDERS
MODEL_PATH = "/home/dv/monkey_detector/monkey_vocal_model.tflite"
# This is the base folder where your TEST folder lives
MONKEY_DIR = "/home/dv/monkey_detector/dataset/TEST/Monkey_dataset"
ENV_DIR = "/home/dv/monkey_detector/dataset/TEST/Environment_Sounds"

# Load TFLite Model
interpreter = tflite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

def predict(file_path):
    try:
        # Load 3 seconds of audio
        y, sr = librosa.load(file_path, sr=16000, duration=3)
        
        # Pad with zeros if the file is shorter than 3 seconds
        if len(y) < 16000 * 3:
            y = np.pad(y, (0, 16000 * 3 - len(y)))
            
        # Feature Extraction
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, n_fft=1024, hop_length=512)
        db_mel = librosa.power_to_db(mel, ref=np.max)
        norm_mel = (db_mel - db_mel.min()) / (db_mel.max() - db_mel.min() + 1e-6)

        # Ensure shape is exactly 128x94
        if norm_mel.shape[1] > 94:
            norm_mel = norm_mel[:, :94]
        else:
            norm_mel = np.pad(norm_mel, ((0, 0), (0, 94 - norm_mel.shape[1])), mode='constant')

        input_tensor = norm_mel[np.newaxis, ..., np.newaxis].astype(np.float32)
        interpreter.set_tensor(input_details[0]['index'], input_tensor)
        interpreter.invoke()
        
        # Returns probability of Class 1 (Monkey)
        return interpreter.get_tensor(output_details[0]['index'])[0][1]
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

# 2. RUN EVALUATION
# Dictionary to store results: True means model thought it was a Monkey
results = {'monkey': [], 'env': []}

print("-" * 40)
print("STARTING BATCH TEST ON DATASET")
print("-" * 40)

# Process Monkey Folder
monkey_files = glob.glob(os.path.join(MONKEY_DIR, "*"))
print(f"Testing {len(monkey_files)} files in Monkey_dataset...")
for f in monkey_files:
    score = predict(f)
    if score is not None:
        results['monkey'].append(score > 0.5)

# Process Environment Folder
env_files = glob.glob(os.path.join(ENV_DIR, "*"))
print(f"Testing {len(env_files)} files in Environment_Sounds...")
for f in env_files:
    score = predict(f)
    if score is not None:
        results['env'].append(score > 0.5)

# 3. CALCULATE AND PRINT ACCURACY
if len(results['monkey']) > 0 and len(results['env']) > 0:
    m_acc = (sum(results['monkey']) / len(results['monkey'])) * 100
    # For env, accuracy is when the model predicts False (not a monkey)
    e_acc = ((len(results['env']) - sum(results['env'])) / len(results['env'])) * 100
    
    print("\n" + "="*35)
    print(f"Monkey Detection Rate: {m_acc:.2f}%")
    print(f"Environment Clean Rate: {e_acc:.2f}%")
    print(f"OVERALL ACCURACY: {(m_acc + e_acc)/2:.2f}%")
    print("="*35)
else:
    print("\nError: No files found. Check your folder paths!")