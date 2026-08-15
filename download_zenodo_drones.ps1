$destFolder = "C:\Users\rache\Desktop\DroneModel\Data\Drone"
$tempDir = "C:\Users\rache\Desktop\DroneModel\temp_zenodo"

New-Item -ItemType Directory -Force -Path $tempDir | Out-Null
New-Item -ItemType Directory -Force -Path $destFolder | Out-Null

$files = @(
    @{ name = "X4_D1_MATRICE300.zip"; url = "https://zenodo.org/records/15190811/files/X4_D1_MATRICE300.zip?download=1" },
    @{ name = "X4_D2_MAVIC3.zip"; url = "https://zenodo.org/records/15190811/files/X4_D2_MAVIC3.zip?download=1" }
)

foreach ($f in $files) {
    $zipPath = Join-Path $tempDir $f.name
    $extractPath = Join-Path $tempDir ($f.name -replace "\.zip$", "")
    
    Write-Host "Downloading $($f.name)..."
    Invoke-WebRequest -Uri $f.url -OutFile $zipPath -UserAgent "Mozilla/5.0"
    
    Write-Host "Extracting $($f.name)..."
    Expand-Archive -Path $zipPath -DestinationPath $extractPath -Force
    
    Write-Host "Copying WAV files to $destFolder..."
    $wavs = Get-ChildItem -Path $extractPath -Recurse -Filter "*.wav"
    $count = 0
    foreach ($w in $wavs) {
        $prefix = $f.name -replace '\.zip$', ''
        $newName = "$prefix`_$($w.Name)"
        Copy-Item -Path $w.FullName -Destination (Join-Path $destFolder $newName) -Force
        $count++
    }
    Write-Host "Copied $count WAV files from $($f.name)."
    
    Write-Host "Cleaning up $($f.name)..."
    Remove-Item -Path $zipPath -Force -ErrorAction SilentlyContinue
    Remove-Item -Path $extractPath -Recurse -Force -ErrorAction SilentlyContinue
}

Remove-Item -Path $tempDir -Recurse -Force -ErrorAction SilentlyContinue
Write-Host "All Zenodo downloads and extractions completed successfully!"
