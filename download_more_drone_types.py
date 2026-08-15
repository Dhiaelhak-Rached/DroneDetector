import subprocess
import zipfile
import shutil
from pathlib import Path

drone_dest = Path(r"C:\Users\rache\Desktop\DroneModel\Data\Drone")
temp_dir = Path(r"C:\Users\rache\Desktop\DroneModel\temp_more_drones")

drone_dest.mkdir(parents=True, exist_ok=True)
temp_dir.mkdir(parents=True, exist_ok=True)

downloads = [
    ("X6_D12_YuneecH520.zip", "https://zenodo.org/records/15190811/files/X6_D12_YuneecH520.zip?download=1"),
    ("X6_D16_Y6.zip", "https://zenodo.org/records/15190811/files/X6_D16_Y6.zip?download=1")
]

for filename, url in downloads:
    zip_path = temp_dir / filename
    extract_path = temp_dir / filename.replace(".zip", "")
    
    print(f"Downloading {filename} via curl with auto-retry...")
    cmd = ["curl.exe", "-L", "-C", "-", "--retry", "5", "--retry-delay", "3", "-o", str(zip_path), url]
    res = subprocess.run(cmd)
    
    if res.returncode != 0 or not zip_path.is_file():
        print(f"Failed to download {filename}")
        continue
        
    print(f"Extracting {filename}...")
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_path)
    except Exception as e:
        print(f"Error extracting {filename}: {e}")
        continue
        
    print(f"Copying WAV files from {filename} to {drone_dest}...")
    copied = 0
    prefix = filename.replace(".zip", "")
    for wav_file in extract_path.rglob("*.wav"):
        target_name = f"{prefix}_{wav_file.name}"
        shutil.copy(wav_file, drone_dest / target_name)
        copied += 1
        
    print(f"Successfully added {copied} WAV files from {filename}.")
    
    print(f"Cleaning up temporary files for {filename}...")
    zip_path.unlink(missing_ok=True)
    shutil.rmtree(extract_path, ignore_errors=True)

shutil.rmtree(temp_dir, ignore_errors=True)
print("Hexacopter and Y6 multirotor downloads complete!")
