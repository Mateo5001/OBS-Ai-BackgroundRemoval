# Downloads what the build needs and the repo doesn't include. Used locally and in CI.
#   - ONNX Runtime (DirectML build) + DirectML redistributable, from NuGet -> deps/
#   - Segmentation models -> data/models/
# Anything already present is skipped; pass -Force to download again.
param(
    [string]$OrtVersion = '1.20.1',
    [string]$DmlVersion = '1.15.2',
    [switch]$Force
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$root = Split-Path $PSScriptRoot -Parent
$tmp = Join-Path ([IO.Path]::GetTempPath()) 'obs-ai-bgremoval-setup'
New-Item -ItemType Directory -Force $tmp | Out-Null

function Get-NuGet($id, $version, $dest, $check) {
    if (-not $Force -and (Test-Path (Join-Path $dest $check))) { Write-Host "ok  $id"; return }
    Write-Host "==> $id $version"
    $zip = Join-Path $tmp "$id.zip"
    Invoke-WebRequest "https://www.nuget.org/api/v2/package/$id/$version" -OutFile $zip
    Remove-Item $dest -Recurse -Force -ErrorAction SilentlyContinue
    Expand-Archive $zip $dest
}

function Get-Model($url, $name) {
    $out = Join-Path $root "data\models\$name"
    if (-not $Force -and (Test-Path $out)) { Write-Host "ok  $name"; return }
    Write-Host "==> $name"
    New-Item -ItemType Directory -Force (Split-Path $out) | Out-Null
    Invoke-WebRequest $url -OutFile $out
}

Get-NuGet 'Microsoft.ML.OnnxRuntime.DirectML' $OrtVersion (Join-Path $root 'deps\onnxruntime') 'runtimes\win-x64\native\onnxruntime.dll'
Get-NuGet 'Microsoft.AI.DirectML' $DmlVersion (Join-Path $root 'deps\directml') 'bin\x64-win\DirectML.dll'

# MediaPipe Selfie Segmentation, landscape (Apache-2.0): the "Fast" model
Get-Model 'https://huggingface.co/onnx-community/mediapipe_selfie_segmentation_landscape/resolve/main/onnx/model.onnx' 'selfie_segmentation.onnx'
# Robust Video Matting (GPL-3.0): the "Quality" model
Get-Model 'https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx' 'rvm_mobilenetv3_fp32.onnx'

Remove-Item $tmp -Recurse -Force
Write-Host 'Listo. Compila con: cmake --preset windows-vs2026 ; cmake --build --preset windows-vs2026'
