import numpy as np
from scipy.io import wavfile
import scipy.signal as signal
from pathlib import Path

def generate_noise(color, duration, sr):
    samples = int(duration * sr)
    white = np.random.randn(samples)
    if color == 'white':
        return white
    elif color == 'pink':
        b, a = signal.butter(1, 0.05)
        return signal.lfilter(b, a, white)
    elif color == 'brown':
        return np.cumsum(white)
    return white

def normalize(audio):
    peak = np.max(np.abs(audio))
    return audio / peak if peak > 0 else audio

sr = 16000
duration = 60 # 60 seconds of high quality negative training data

t = np.linspace(0, duration, sr * duration, endpoint=False)

# --- 1. Air Conditioner ---
# Pink noise base + 60Hz compressor hum + 120Hz harmonic
ac_noise = generate_noise('pink', duration, sr)
hum60 = np.sin(2 * np.pi * 60 * t) * 0.4
hum120 = np.sin(2 * np.pi * 120 * t) * 0.15
ac = ac_noise + hum60 + hum120
# Lowpass filter to simulate being inside/muffled
b_ac, a_ac = signal.butter(2, 1000 / (sr/2), 'low')
ac = signal.lfilter(b_ac, a_ac, ac)
# Export
ac = np.int16(normalize(ac) * 32767 * 0.7)

# --- 2. Box Fan ---
# Brown noise base + amplitude modulation for blade whirring
fan_noise = generate_noise('brown', duration, sr)
# Blade rotation at roughly 1200 RPM = 20 Hz
blade_mod = 1.0 + 0.2 * np.sin(2 * np.pi * 20 * t)
fan = fan_noise * blade_mod
b_fan, a_fan = signal.butter(1, 600 / (sr/2), 'low')
fan = signal.lfilter(b_fan, a_fan, fan)
# Export
fan = np.int16(normalize(fan) * 32767 * 0.6)

# Save to NoDrone folder
dest = Path(r"C:\Users\rache\Desktop\DroneModel\Data\NoDrone")
dest.mkdir(parents=True, exist_ok=True)

wavfile.write(dest / "synthetic_air_conditioner.wav", sr, ac)
wavfile.write(dest / "synthetic_box_fan.wav", sr, fan)

print(f"Successfully generated synthetic_air_conditioner.wav and synthetic_box_fan.wav in {dest}")
