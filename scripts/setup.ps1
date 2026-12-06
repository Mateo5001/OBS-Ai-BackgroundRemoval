# Downloads everything the build needs (run once):
#   1. Official OBS plugin template (CMake + build system), merged without overwriting our files
#   2. ONNX Runtime (DirectML build) + DirectML redistributable, from NuGet
#   3. MediaPipe Selfie Segmentation model in ONNX format
param(
    [string]$OrtVersion = '1.20.1',
    [string]$DmlVersion = '1.15.2',
    [string]$ModelUrl = 'https://huggingface.co/onnx-community/mediapipe_selfie_segmentation_landscape/resolve/main/onnx/model.onnx'
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$root = Split-Path $PSScriptRoot -Parent
$tmp = Join-Path $env:TEMP 'obs-ai-bgremoval-setup'
Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory $tmp | Out-Null
$utf8 = New-Object System.Text.UTF8Encoding $false

# 1. Plugin template
Write-Host '==> obs-plugintemplate'
git clone --depth 1 https://github.com/obsproject/obs-plugintemplate (Join-Path $tmp 'template')
if ($LASTEXITCODE -ne 0) { throw 'git clone failed' }
$tpl = Join-Path $tmp 'template'
Get-ChildItem $tpl -Recurse -File -Force | Where-Object { $_.FullName -notmatch '\\\.git\\' } | ForEach-Object {
    $dst = Join-Path $root $_.FullName.Substring($tpl.Length + 1)
    if (-not (Test-Path $dst)) {
        New-Item -ItemType Directory -Force (Split-Path $dst) | Out-Null
        Copy-Item $_.FullName $dst
    }
}

$cml = Join-Path $root 'CMakeLists.txt'
if (-not (Select-String -Path $cml -SimpleMatch 'onnxruntime.cmake' -Quiet)) {
    Add-Content $cml ("`r`n" + 'include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/onnxruntime.cmake")')
}

$bs = Join-Path $root 'buildspec.json'
$spec = Get-Content $bs -Raw | ConvertFrom-Json
$spec.name = 'obs-ai-bgremoval'
$spec.displayName = 'AI Background Removal'
$spec.version = '0.1.0'
[IO.File]::WriteAllText($bs, ($spec | ConvertTo-Json -Depth 20), $utf8)

# Visual Studio 2026 preset (template defaults to VS 2022)
$userPresets = @'
{
  "version": 8,
  "configurePresets": [
    {
      "name": "windows-vs2026",
      "inherits": "windows-x64",
      "generator": "Visual Studio 18 2026",
      "binaryDir": "${sourceDir}/build_x64"
    }
  ],
  "buildPresets": [
    { "name": "windows-vs2026", "configurePreset": "windows-vs2026", "configuration": "RelWithDebInfo" }
  ]
}
'@
[IO.File]::WriteAllText((Join-Path $root 'CMakeUserPresets.json'), $userPresets, $utf8)

# 2. ONNX Runtime + DirectML
function Get-NuGet($id, $version, $dest) {
    Write-Host "==> $id $version"
    $zip = Join-Path $tmp "$id.zip"
    Invoke-WebRequest "https://www.nuget.org/api/v2/package/$id/$version" -OutFile $zip
    Remove-Item $dest -Recurse -Force -ErrorAction SilentlyContinue
    Expand-Archive $zip $dest
}
Get-NuGet 'Microsoft.ML.OnnxRuntime.DirectML' $OrtVersion (Join-Path $root 'deps\onnxruntime')
Get-NuGet 'Microsoft.AI.DirectML' $DmlVersion (Join-Path $root 'deps\directml')

# 3. Model
Write-Host '==> model'
$modelDir = Join-Path $root 'data\models'
New-Item -ItemType Directory -Force $modelDir | Out-Null
Invoke-WebRequest $ModelUrl -OutFile (Join-Path $modelDir 'selfie_segmentation.onnx')
# Robust Video Matting (GPL-3.0): the "Quality" model
Invoke-WebRequest 'https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx' -OutFile (Join-Path $modelDir 'rvm_mobilenetv3_fp32.onnx')

Remove-Item $tmp -Recurse -Force
Write-Host 'Listo. Compila con: cmake --preset windows-vs2026 ; cmake --build --preset windows-vs2026'
