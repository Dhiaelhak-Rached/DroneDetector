import subprocess
import numpy as np
from scipy.io import wavfile
import scipy.signal as signal
from pathlib import Path

nodrone_dir = Path(r"C:\Users\rache\Desktop\DroneModel\Data\NoDrone")
nodrone_dir.mkdir(parents=True, exist_ok=True)

# -------------------------------------------------------------
# 1. Synthesize Exhibition Hall & Crowd Babble Audio (Option 3)
# -------------------------------------------------------------
def normalize(audio):
    peak = np.max(np.abs(audio))
    return audio / peak if peak > 0 else audio

sr = 16000
duration = 60 # 60 seconds
t = np.linspace(0, duration, sr * duration, endpoint=False)

# A. Exhibition Hall Soundscape (Muffled room reflections, low hum, chatter modulation)
white = np.random.randn(int(duration * sr))
b_hall, a_hall = signal.butter(2, [150 / (sr/2), 3500 / (sr/2)], 'bandpass')
hall_base = signal.lfilter(b_hall, a_hall, white)

# Room resonance + crowd murmur modulation (0.2 Hz to 2.5 Hz chatter waves)
crowd_wave = (1.0 + 0.3 * np.sin(2 * np.pi * 0.8 * t)) * (1.0 + 0.25 * np.cos(2 * np.pi * 2.1 * t))
exhibition_audio = hall_base * crowd_wave
exhibition_pcm = np.int16(normalize(exhibition_audio) * 32767 * 0.65)

wavfile.write(nodrone_dir / "synthetic_exhibition_hall.wav", sr, exhibition_pcm)
print("Saved synthetic_exhibition_hall.wav")

# B. Multi-Speaker Crowd Babble (Overlapping speech formants: 300Hz, 800Hz, 2500Hz)
f1 = np.sin(2 * np.pi * 320 * t + np.sin(2 * np.pi * 3.5 * t) * 2.0)
f2 = np.sin(2 * np.pi * 750 * t + np.cos(2 * np.pi * 4.2 * t) * 3.0)
f3 = np.sin(2 * np.pi * 2400 * t + np.sin(2 * np.pi * 2.8 * t) * 1.5)
babble_base = (f1 * 0.4 + f2 * 0.35 + f3 * 0.25) * hall_base
babble_pcm = np.int16(normalize(babble_base) * 32767 * 0.65)

wavfile.write(nodrone_dir / "synthetic_crowd_babble.wav", sr, babble_pcm)
print("Saved synthetic_crowd_babble.wav")

# -------------------------------------------------------------
# 2. Download Real Public Venue & Crowd Noise (Options 1 & 2)
# -------------------------------------------------------------
hf_base_url = "https://huggingface.co/datasets/AxonData/background-noise-detection-dataset/resolve/main/sample%20noise%20dataset%20by%20Axon%20Labs/airport"
files_to_download = ["0.wav", "4.wav", "10.wav", "14.wav", "15.wav"]

for f in files_to_download:
    url = f"{hf_base_url}/{f}"
    dest_path = nodrone_dir / f"crowd_concourse_public_{f}"
    print(f"Downloading {f} from HuggingFace...")
    cmd = ["curl.exe", "-L", "-s", "-o", str(dest_path), url]
    subprocess.run(cmd)
    if dest_path.is_file() and dest_path.stat().st_size > 0:
        mb_size = dest_path.stat().st_size / (1024 * 1024)
        print(f"Successfully downloaded {dest_path.name} ({mb_size:.2f} MB)")

print("All exhibition, crowd babble, and indoor ambiance sounds processed!")
