import numpy as np
from scipy.io import wavfile
import scipy.signal as signal
from pathlib import Path

def generate_drone_profile(base_hz, duration, sr, num_harmonics=5, wobble_hz=0.5):
    t = np.linspace(0, duration, sr * duration, endpoint=False)
    
    # Base pink noise for rotor wash (wind turbulence)
    samples = int(duration * sr)
    white = np.random.randn(samples)
    b_pink, a_pink = signal.butter(1, 0.1)
    pink_noise = signal.lfilter(b_pink, a_pink, white)
    
    audio = pink_noise * 0.12 # ambient rotor noise
    
    # Motor RPM wobble (simulating wind resistance and flight controller micro-adjustments)
    wobble = np.sin(2 * np.pi * wobble_hz * t) * (base_hz * 0.02)
    
    # Add harmonics (Blade Pass Frequencies)
    for i in range(1, num_harmonics + 1):
        # Higher harmonics drop off in amplitude
        amp = 1.0 / (i ** 1.3)
        freq = base_hz * i
        
        # Integrate frequency + wobble to get instantaneous phase
        # Phase = integral of 2*pi * (freq + wobble_mod) dt
        wobble_mod = np.sin(2 * np.pi * wobble_hz * t) * (0.01 * freq) 
        inst_phase = 2 * np.pi * freq * t + (wobble_mod / (2 * np.pi * wobble_hz))
        
        harmonic = np.sin(inst_phase) * amp
        audio += harmonic
        
    # Add a bit of high-freq motor buzz
    buzz = np.random.randn(samples) * 0.03
    audio += buzz
    
    # Normalize to prevent clipping
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak
    
    return np.int16(audio * 32767 * 0.7)

sr = 16000
duration = 45 # 45 seconds per drone type for lots of training windows

# 1. Medium Consumer Drone (e.g., DJI Phantom/Mavic style, ~6000 RPM)
# Base frequency around 100 Hz, stable flight.
phantom = generate_drone_profile(base_hz=100, duration=duration, sr=sr, wobble_hz=0.3)

# 2. FPV Racing Drone (Small, super fast RPM, shrill and agile)
# Base frequency much higher (~250 Hz), fewer dominant harmonics, erratic wobble.
fpv = generate_drone_profile(base_hz=250, duration=duration, sr=sr, num_harmonics=3, wobble_hz=1.5)

# 3. Heavy Lift Commercial Drone (e.g., DJI Matrice / Hexacopter)
# Large props, slow RPM, deep hum, many rich lower harmonics.
heavy = generate_drone_profile(base_hz=60, duration=duration, sr=sr, num_harmonics=8, wobble_hz=0.1)

dest = Path(r"C:\Users\rache\Desktop\DroneModel\Data\Drone")
dest.mkdir(parents=True, exist_ok=True)

wavfile.write(dest / "drone_type_medium_phantom.wav", sr, phantom)
wavfile.write(dest / "drone_type_small_fpv.wav", sr, fpv)
wavfile.write(dest / "drone_type_heavy_hexacopter.wav", sr, heavy)

print(f"Successfully generated 3 distinct synthetic drone profiles in {dest}")
