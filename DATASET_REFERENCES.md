# Dataset References & Data Attribution

This document serves as the master registry and attribution catalog for all training, validation, and diagnostic audio data integrated into the **DroneModel** acoustic detection system.

---

## 🚁 1. Drone Data (`Data/Drone`)
* **Total Files:** 2,604 audio files
* **Total Storage Size:** ~4.99 GB
* **Target Classes:** Quadcopters, Hexacopters, Micro Drones, Heavy Industrial Drones, Coaxial Multirotors, Precision RTK Drones, Camera Drones, and FPV Racers.

### A. Real-World Multirotor Acoustic Corpus (Zenodo)
* **Author / Institution:** Marzena Mięsikowska et al., Kielce University of Technology, Poland
* **DOI / Access:** [10.5281/zenodo.15190811](https://doi.org/10.5281/zenodo.15190811)
* **Funding:** National Science Centre, Poland (Grant No. 2022/06/X/ST7/00586)
* **License:** Creative Commons Attribution 4.0 International (CC-BY 4.0)
* **Integrated Drone Categories (13 Distinct Models / Flight Sessions):**
  1. `X4_D9_Phantom4` & `X4_D17_Phantom4` — **DJI Phantom 4** (Classic prosumer quadcopter — 182 files)
  2. `X4_D6_Mavic2Pro` — **DJI Mavic 2 Pro** (Professional Hasselblad quadcopter — 91 files)
  3. `X4_D10_Mavic2Zoom` — **DJI Mavic 2 Zoom** (Variable pitch/speed quadcopter — 90 files)
  4. `X6_D13_YuneecH520ERTK` — **Yuneec Typhoon H520E RTK** (Precision RTK 6-rotor hexacopter — 90 files)
  5. `X6_D15_X6D` — **X6D Industrial Hexacopter** (Custom heavy-payload 6-rotor platform — 90 files)
  6. `X4_D1_MATRICE300` — **DJI Matrice 300** (Heavy Commercial Quadcopter — 90 files)
  7. `X4_D2_MAVIC3` — **DJI Mavic 3** (Standard Multirotor Quadcopter — 90 files)
  8. `X4_D3_MavicAir2S` — **DJI Mavic Air 2S** (Compact Multirotor Quadcopter — 90 files)
  9. `X4_D4_MavicAir2` — **DJI Mavic Air 2** (Compact Multirotor Quadcopter — 90 files)
  10. `X4_D11_MavicMini2` — **DJI Mini 2 / Mavic Mini 2** (Sub-250g Micro Quadcopter — 90 files)
  11. `X6_D12_YuneecH520` — **Yuneec Typhoon H520** (Commercial 6-Rotor Hexacopter — 90 files)
  12. `X6_D14_S900` — **DJI Spreading Wings S900** (Heavy Industrial Hexacopter — 90 files)
  13. `X6_D16_Y6` — **Y6 Multirotor** (Coaxial 6-Motor Drone — 90 files)

### B. Sara Al-Emadi Drone Audio Dataset
* **Author / Source:** Sara Al-Emadi et al.
* **Access Link:** [GitHub Repository](https://github.com/saraalemadi/DroneAudioDataset)
* **Details:** 1,332 indoor/outdoor multirotor propeller audio clips recorded across various throttle levels.

### C. Synthetic Multirotor Acoustic Signatures
* **Source:** Native Python mathematical rotor physics synthesizer (`generate_drones.py`)
* **Details:** Pristine 16,000 Hz acoustic profiles modeling blade-pass frequencies (BPF) and harmonics:
  * `drone_type_medium_phantom.wav` — Medium Quadcopter (~6,000 RPM, 100 Hz fundamental)
  * `drone_type_small_fpv.wav` — High-RPM FPV Racing Drone (~15,000 RPM, 250 Hz fundamental)
  * `drone_type_heavy_hexacopter.wav` — Heavy Lift Multirotor (~3,600 RPM, 60 Hz fundamental)

### D. Project Baseline Sessions
* **Details:** Local outdoor flying drone audio recordings (`1-[AudioTrimmer.com].wav` to `4-[AudioTrimmer.com].wav`, `Flying_Drone_Sound_Effect.wav`, `audiox.wav`).

---

## 🌲 2. No-Drone / Background Data (`Data/NoDrone`)
* **Total Files:** 2,701 audio files
* **Total Storage Size:** ~263.1 MB
* **Target Soundscapes:** Exhibition halls, trade show booths, crowd chatter babble, auditoriums, cafeterias, HVAC air conditioners, box fans, airports, subway concourses, and urban ambient noise.

### A. Speech-Free Ambient Concourse & Public Venue Dataset
* **Source:** Hugging Face ([`AxonData/background-noise-detection-dataset`](https://huggingface.co/datasets/AxonData/background-noise-detection-dataset))
* **Details:** 2,680+ real-world ambient sound recordings covering airport terminals, public concourses, subways, and street noise.

### B. NOIZEUS Speech & Non-Stationary Noise Corpus
* **Author / Institution:** Speech Processing Lab, University of Texas at Dallas
* **Access Link:** [UT Dallas Speech Lab](https://ecs.utdallas.edu/loizou/speech/noizeus/)
* **Details:** Real trade show exhibition hall acoustics & babble crowd noise.

### C. ESC-50 Environmental Sound Dataset
* **Author / Source:** Karol J. Piczak
* **Access Link:** [GitHub Repository](https://github.com/karolpiczak/ESC-50)
* **Details:** Selected environmental noise categories (vacuum cleaner, washing machine, wind).

### D. Synthetic Indoor & Venue Soundscape Suite
* **Source:** Native Python acoustic synthesizer (`generate_hvac.py` & `fetch_convention_exhibition_data.py` & `fetch_convention_exhibition_data.py`)
* **Details:** 16,000 Hz soundscapes protecting against venue false alarms:
  * `synthetic_air_conditioner.wav` — Muffled compressor hum (60Hz/120Hz harmonics + pink noise)
  * `synthetic_box_fan.wav` — Industrial fan whirring (20Hz amplitude modulated brown noise)
  * `synthetic_exhibition_hall.wav` — Trade show booth chatter & venue HVAC
  * `synthetic_crowd_babble.wav` — Multi-speaker overlapping speech formants (300Hz, 750Hz, 2400Hz)
  * `synthetic_convention_hall.wav` — Echoey convention hall room reflections
  * `synthetic_auditorium_conference.wav` — Auditorium lecture hall background murmur & mic hum
  * `synthetic_cafeteria_foodcourt.wav` — High-density cafeteria chatter & silverware clicks

### E. Project Baseline Sessions
* **Details:** Local background session recordings (`audio.wav`, `crunchy_chewing_sound_effect.wav`).

---

## 🛠️ Data Maintenance & Pipeline Updates
Whenever new datasets are added or updated, run this status verification script in your terminal to check counts and sizes:

```powershell
$droneCount = (Get-ChildItem Data\Drone -Recurse -File).Count
$droneMB = (Get-ChildItem Data\Drone -Recurse -File | Measure-Object -Property Length -Sum).Sum / 1MB
$noDroneCount = (Get-ChildItem Data\NoDrone -Recurse -File).Count
$noDroneMB = (Get-ChildItem Data\NoDrone -Recurse -File | Measure-Object -Property Length -Sum).Sum / 1MB
Write-Host "Drone class: $droneCount files ($([math]::Round($droneMB, 2)) MB)"
Write-Host "NoDrone class: $noDroneCount files ($([math]::Round($noDroneMB, 2)) MB)"
```
