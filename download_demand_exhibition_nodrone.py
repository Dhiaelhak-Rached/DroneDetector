import subprocess
import zipfile
import shutil
from pathlib import Path

nodrone_dest = Path(r"C:\Users\rache\Desktop\DroneModel\Data\NoDrone")
temp_dir = Path(r"C:\Users\rache\Desktop\DroneModel\temp_nodrone_demand")

nodrone_dest.mkdir(parents=True, exist_ok=True)
temp_dir.mkdir(parents=True, exist_ok=True)

# 1. DEMAND Exhibition, Conference, Hallway, Cafeteria, and Public Concourse Packages
demand_packages = [
    ("OHALLWAY_16k.zip", "https://zenodo.org/records/1227121/files/OHALLWAY_16k.zip?download=1"),
    ("OMEETING_16k.zip", "https://zenodo.org/records/1227121/files/OMEETING_16k.zip?download=1"),
    ("OOFFICE_16k.zip", "https://zenodo.org/records/1227121/files/OOFFICE_16k.zip?download=1"),
    ("PCAFETER_16k.zip", "https://zenodo.org/records/1227121/files/PCAFETER_16k.zip?download=1"),
    ("PRESTO_16k.zip", "https://zenodo.org/records/1227121/files/PRESTO_16k.zip?download=1"),
    ("PSTATION_16k.zip", "https://zenodo.org/records/1227121/files/PSTATION_16k.zip?download=1"),
    ("SPSQUARE_16k.zip", "https://zenodo.org/records/1227121/files/SPSQUARE_16k.zip?download=1")
]

for filename, url in demand_packages:
    zip_path = temp_dir / filename
    extract_path = temp_dir / filename.replace(".zip", "")
    
    print(f"Downloading {filename} from Zenodo...")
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
        
    print(f"Copying WAV files from {filename} to {nodrone_dest}...")
    copied = 0
    prefix = filename.replace(".zip", "")
    for wav_file in extract_path.rglob("*.wav"):
        target_name = f"demand_{prefix}_{wav_file.name}"
        shutil.copy(wav_file, nodrone_dest / target_name)
        copied += 1
        
    print(f"Successfully added {copied} WAV channels from {filename}.")
    
    print(f"Cleaning up temporary files for {filename}...")
    zip_path.unlink(missing_ok=True)
    shutil.rmtree(extract_path, ignore_errors=True)

# 2. AxonData Remaining Street & Public Concourse Noise Files
hf_base = "https://huggingface.co/datasets/AxonData/background-noise-detection-dataset/resolve/main/sample%20noise%20dataset%20by%20Axon%20Labs"
street_files = [f"street/{i}.wav" for i in range(11)]
subway_files = [f"subway/{i}.wav" for i in range(1, 10)]

for item in street_files + subway_files:
    category, fname = item.split("/")
    url = f"{hf_base}/{category}/{fname}"
    out_name = f"axon_{category}_{fname}"
    dest_path = nodrone_dest / out_name
    print(f"Downloading {out_name}...")
    cmd = ["curl.exe", "-L", "-s", "-o", str(dest_path), url]
    subprocess.run(cmd)
    if dest_path.is_file() and dest_path.stat().st_size > 0:
        mb = dest_path.stat().st_size / (1024 * 1024)
        print(f"Saved {out_name} ({mb:.2f} MB)")

shutil.rmtree(temp_dir, ignore_errors=True)
print("All DEMAND and AxonData exhibition/public indoor soundscapes processed successfully!")
