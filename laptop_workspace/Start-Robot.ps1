$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$env:VIRTUAL_ENV = "$PSScriptRoot\.venv-lr061"
$ffmpegBin = Get-ChildItem -LiteralPath "$PSScriptRoot\tools\ffmpeg8" -Directory | ForEach-Object { Join-Path $_.FullName 'bin' } | Select-Object -First 1
$env:PATH = "$PSScriptRoot\.venv-lr061\Scripts;$ffmpegBin;" + $env:PATH
$env:HF_HOME = "$PSScriptRoot\data\huggingface"
$env:UV_CACHE_DIR = "$PSScriptRoot\tools\cache"
Write-Host 'GRIP workspace: LeRobot 0.6.1, CUDA PyTorch 2.11.0, MuJoCo 4.0.1.'
Write-Host 'Repo: repos/grip. Check setup: python scripts/diagnostics/check_setup.py'
Write-Host 'Base and shoulder profile tests passed. Other joints and full trajectories still need testing.'
