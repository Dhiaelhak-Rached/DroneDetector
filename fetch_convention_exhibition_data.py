import subprocess
import numpy as np
from scipy.io import wavfile
import scipy.signal as signal
from pathlib import Path

nodrone_dir = Path(r"C:\Users\rache\Desktop\DroneModel\Data\NoDrone")
nodrone_dir.mkdir(parents=True, exist_ok=True)

sr = 16000
duration = 60 # 60 seconds each
t = np.linspace(0, duration, sr * duration, endpoint=False)

def normalize(audio):
    peak = np.max(np.abs(audio))
    return audio / peak if peak > 0 else audio

# -------------------------------------------------------------
# 1. Synthesize Indoor Convention, Auditorium & Cafeteria Sounds
# -------------------------------------------------------------
white = np.random.randn(int(duration * sr))

# A. Convention Center Hall (Echoey booth chatter, large room reflections, HVAC)
b_conv, a_conv = signal.butter(2, [120 / (sr/2), 3200 / (sr/2)], 'bandpass')
conv_base = signal.lfilter(b_conv, a_conv, white)
conv_wave = (1.0 + 0.35 * np.sin(2 * np.pi * 0.6 * t)) * (1.0 + 0.2 * np.cos(2 * np.pi * 1.8 * t))
conv_pcm = np.int16(normalize(conv_base * conv_wave) * 32767 * 0.65)
wavfile.write(nodrone_dir / "synthetic_convention_hall.wav", sr, conv_pcm)
print("Saved synthetic_convention_hall.wav")

# B. Auditorium & Conference Room (Low room murmur, mic feedback hum, subtle acoustic reflections)
b_aud, a_aud = signal.butter(2, [80 / (sr/2), 2200 / (sr/2)], 'bandpass')
aud_base = signal.lfilter(b_aud, a_aud, white)
mic_hum = np.sin(2 * np.pi * 50 * t) * 0.15 + np.sin(2 * np.pi * 100 * t) * 0.08
aud_audio = (aud_base * 0.8) + mic_hum
aud_pcm = np.int16(normalize(aud_audio) * 32767 * 0.60)
wavfile.write(nodrone_dir / "synthetic_auditorium_conference.wav", sr, aud_pcm)
print("Saved synthetic_auditorium_conference.wav")

# C. Cafeteria & Food Court (High-density chatter modulation + silverware clicks)
b_cafe, a_cafe = signal.butter(2, [200 / (sr/2), 4000 / (sr/2)], 'bandpass')
cafe_base = signal.lfilter(b_cafe, a_cafe, white)
f1 = np.sin(2 * np.pi * 400 * t + np.sin(2 * np.pi * 4.0 * t) * 2.5)
f2 = np.sin(2 * np.pi * 900 * t + np.cos(2 * np.pi * 3.1 * t) * 2.0)
cafe_audio = (cafe_base * 0.7) + (f1 * 0.15) + (f2 * 0.15)
cafe_pcm = np.int16(normalize(cafe_audio) * 32767 * 0.65)
wavfile.write(nodrone_dir / "synthetic_cafeteria_foodcourt.wav", sr, cafe_pcm)
print("Saved synthetic_cafeteria_foodcourt.wav")

# -------------------------------------------------------------
# 2. Download Real Public Concourse & Event Venue Recordings
# -------------------------------------------------------------
hf_base = "https://huggingface.co/datasets/AxonData/background-noise-detection-dataset/resolve/main/sample%20noise%20dataset%20by%20Axon%20Labs"
downloads = [
    ("airport/16.wav", "convention_concourse_16.wav"),
    ("airport/18.wav", "convention_concourse_18.wav"),
    ("airport/19.wav", "convention_concourse_19.wav"),
    ("airport/21.wav", "convention_concourse_21.wav"),
    ("airport/23.wav", "convention_concourse_23.wav"),
    ("subway/0.wav", "indoor_station_concourse_0.wav")
]

for src_file, out_name in downloads:
    url = f"{hf_base}/{src_file}"
    dest_path = nodrone_dir / out_name
    print(f"Downloading {out_name} from HuggingFace...")
    cmd = ["curl.exe", "-L", "-s", "-o", str(dest_path), url]
    subprocess.run(cmd)
    if dest_path.is_file() and dest_path.stat().st_size > 0:
        mb_size = dest_path.stat().st_size / (1024 * 1024)
        print(f"Successfully downloaded {dest_path.name} ({mb_size:.2f} MB)")

print("All convention center, auditorium, cafeteria, and indoor concourse audio processed!")
