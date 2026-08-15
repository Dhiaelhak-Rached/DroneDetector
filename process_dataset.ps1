$tempZip = "C:\Users\rache\Desktop\DroneModel\temp_dataset.zip"
$extractDir = "C:\Users\rache\Desktop\DroneModel\temp_extract"

Write-Host "Extracting $tempZip to $extractDir ..."
Expand-Archive -Path $tempZip -DestinationPath $extractDir -Force

$droneSrc = "$extractDir\DroneAudioDataset-master\Binary_Drone_Audio\yes_drone"
$noDroneSrc = "$extractDir\DroneAudioDataset-master\Binary_Drone_Audio\unknown"

$droneDest = "C:\Users\rache\Desktop\DroneModel\Data\Drone"
$noDroneDest = "C:\Users\rache\Desktop\DroneModel\Data\NoDrone"

$currentDroneSize = (Get-ChildItem $droneDest -Recurse -File | Measure-Object -Property Length -Sum).Sum
if ($null -eq $currentDroneSize) { $currentDroneSize = 0 }
$currentNoDroneSize = (Get-ChildItem $noDroneDest -Recurse -File | Measure-Object -Property Length -Sum).Sum
if ($null -eq $currentNoDroneSize) { $currentNoDroneSize = 0 }

$maxDroneBytes = (200 * 1024 * 1024) - $currentDroneSize
$maxNoDroneBytes = (200 * 1024 * 1024) - $currentNoDroneSize

if ($maxDroneBytes -lt 0) { $maxDroneBytes = 0 }
if ($maxNoDroneBytes -lt 0) { $maxNoDroneBytes = 0 }

Write-Host "Need to add up to $([math]::Round($maxDroneBytes/1MB, 2)) MB to Drone."
Write-Host "Need to add up to $([math]::Round($maxNoDroneBytes/1MB, 2)) MB to NoDrone."

function Copy-UpToSize {
    param ($src, $dest, $maxBytes)
    if (-not (Test-Path $src)) {
        Write-Host "Source path not found: $src"
        return
    }
    $files = Get-ChildItem -Path $src -Filter "*.wav" | Sort-Object Name
    $copiedBytes = 0
    $count = 0
    foreach ($file in $files) {
        if ($copiedBytes + $file.Length -gt $maxBytes) { break }
        Copy-Item -Path $file.FullName -Destination $dest -Force
        $copiedBytes += $file.Length
        $count++
    }
    Write-Host "Copied $count files ($([math]::Round($copiedBytes/1MB, 2)) MB) to $dest"
}

Copy-UpToSize -src $droneSrc -dest $droneDest -maxBytes $maxDroneBytes
Copy-UpToSize -src $noDroneSrc -dest $noDroneDest -maxBytes $maxNoDroneBytes

Write-Host "Cleaning up temp files..."
Remove-Item -Path $tempZip -Force
Remove-Item -Path $extractDir -Recurse -Force
Write-Host "Done!"
