import numpy as np
import librosa
import pyaudio
import os
import sys
import ai_edge_litert.interpreter as tflite

# --- SUPPRESS ALSA/JACK WARNINGS FOR A CLEANER OUTPUT ---
# This hides the standard error briefly while PyAudio initializes
sys.stderr = open(os.devnull, 'w')
try:
    p = pyaudio.PyAudio()
finally:
    sys.stderr = sys.__stderr__
# --------------------------------------------------------

# 1. PATH CONFIGURATION
BASE_DIR = "/home/dv/monkey_detector"
MODEL_PATH = os.path.join(BASE_DIR, "monkey_vocal_model.tflite")

# 2. LOAD OPTIMIZED MODEL
if not os.path.exists(MODEL_PATH):
    print(f"CRITICAL ERROR: {MODEL_PATH} not found!")
    print("Please ensure your .tflite file is in the monkey_detector folder.")
    exit()

interpreter = tflite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# 3. AUDIO SETTINGS
SR = 16000
DURATION = 3
CHUNK = 2048  
SILENCE_THRESHOLD = 0.02

# CHANGED: Lowered threshold to 85% to capture predictions between 85% and 100%
CONFIDENCE_THRESHOLD = 0.85 
SMOOTHING_WINDOW = []

# Open the audio stream
stream = p.open(format=pyaudio.paFloat32, 
                channels=1, 
                rate=SR, 
                input=True, 
                frames_per_buffer=CHUNK)

print("\n" + "="*40)
print("  MONKEY DETECTION SYSTEM: ACTIVE")
print(f" Monitoring environment... ")
print("="*40 + "\n")

try:
    while True:
        # 4. CAPTURE 3 SECONDS OF AUDIO
        frames = []
        for _ in range(0, int(SR / CHUNK * DURATION)):
            try:
                data = stream.read(CHUNK, exception_on_overflow=False)
                frames.append(np.frombuffer(data, dtype=np.float32))
            except IOError:
                continue # Skip frames if the Pi lags momentarily
                
        y = np.concatenate(frames)

        # 5. SILENCE FILTER
        rms = np.sqrt(np.mean(y**2))
        if rms < SILENCE_THRESHOLD:
            print(f"Status: [ IDLE ]  Noise Level: {rms:.4f}", end='\r')
            SMOOTHING_WINDOW = [] 
            continue

        # 6. FEATURE EXTRACTION (Matches training)
        mel = librosa.feature.melspectrogram(y=y, sr=SR, n_mels=128, n_fft=1024, hop_length=512)
        db_mel = librosa.power_to_db(mel, ref=np.max)
        
        # Normalization
        norm_mel = (db_mel - db_mel.min()) / (db_mel.max() - db_mel.min() + 1e-6)

        # Reshape to 128x94 (Exact shape from your model)
        if norm_mel.shape[1] > 94:
            norm_mel = norm_mel[:, :94]
        else:
            norm_mel = np.pad(norm_mel, ((0, 0), (0, 94 - norm_mel.shape[1])), mode='constant')

        # Convert to Float32 for TFLite
        input_tensor = norm_mel[np.newaxis, ..., np.newaxis].astype(np.float32)

        # 7. RUN INFERENCE
        interpreter.set_tensor(input_details[0]['index'], input_tensor)
        interpreter.invoke()
        prediction = interpreter.get_tensor(output_details[0]['index'])
        
        # Extract monkey probability score
        monkey_score = prediction[0][1]

        # 8. SMOOTHING (Reduces false positives)
        SMOOTHING_WINDOW.append(monkey_score)
        if len(SMOOTHING_WINDOW) > 2:
            SMOOTHING_WINDOW.pop(0)

        avg_score = np.mean(SMOOTHING_WINDOW)

        # 9. DISPLAY RESULTS
        if avg_score >= CONFIDENCE_THRESHOLD:
            print(f"ALERT: [ !!! MONKEY DETECTED !!! ] Confidence: {avg_score*100:.1f}%")
        else:
            print(f"Status: [ ENVIRONMENT ]        Match: {(1-avg_score)*100:.1f}%", end='\r')

except KeyboardInterrupt:
    print("\n\nShutting down safely...")
finally:
    stream.stop_stream()
    stream.close()
    p.terminate()