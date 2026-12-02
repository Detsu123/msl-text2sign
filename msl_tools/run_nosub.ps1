# Windows: бичлэгийг эхнээс нь дуустал боловсруулна (мэдээ, хүүхэлдэйн кино г.м.).
#   powershell -ExecutionPolicy Bypass -File msl_tools\run_nosub.ps1 -Url "https://www.youtube.com/watch?v=XXXX"
#   ... -Src mnb_tsagiin_khurd -Preset mnb -NoVocals      # Цагийн мэдээ
#   ... -Vid munkh_tunkh_20201025_001                      # аль хэдийн татсан бол
# YouTube хадмал (subtitles.srt) байвал түүнийг ашиглана, байхгүй бол -Asr (chimege|gladia|whisper).
# chimege: $env:CHIMEGE_TOKEN, gladia: $env:GLADIA_API_KEY хэрэгтэй.
param(
    [string]$Url, [string]$Vid, [string]$Who = "mongontulkhuur",
    [string]$Src = "munkh_tunkh", [string]$Preset = "",
    [ValidateSet("chimege", "gladia", "whisper")][string]$Asr = "chimege", [switch]$ForceAsr,
    [string]$Model = "large-v3", [string]$Device = "cpu", [string]$Hf = "",
    [string]$Start = "", [string]$End = "", [double]$Shift = 1.0,
    [switch]$NoVocals, [int]$PreviewT = 120, [string]$DriveDst = ""
)
$ErrorActionPreference = "Stop"
if (-not $Preset) { $Preset = $Src }
if (-not $env:MSL_DATA) { $env:MSL_DATA = Join-Path $PSScriptRoot "..\msl-data" }
$env:MSL_DATA = [IO.Path]::GetFullPath($env:MSL_DATA)
$env:PYTHONUTF8 = "1"
Set-Location (Join-Path $PSScriptRoot "..")
function Run { & python @args; if ($LASTEXITCODE -ne 0) { throw "ALDAA: python $($args -join ' ')" } }

if (-not $Vid) {
    if (-not $Url) { throw "-Url esvel -Vid ogno uu." }
    $ErrorActionPreference = "Continue"
    $d = (& python -m yt_dlp --print upload_date $Url 2>$null | Select-Object -Last 1)
    $ErrorActionPreference = "Stop"
    if ($d -notmatch '^\d{8}$') { $d = Get-Date -Format yyyyMMdd }
    $raw = Join-Path $env:MSL_DATA "00_raw\$Src"
    $before = @(if (Test-Path $raw) { Get-ChildItem $raw -Directory | ForEach-Object Name })
    Run msl_tools\download.py --source $Src --date $d --url $Url --who $Who
    $Vid = Get-ChildItem $raw -Directory | ForEach-Object Name | Where-Object { $before -notcontains $_ } | Select-Object -First 1
    if (-not $Vid) { throw "ALDAA: shine bichleg uussengui" }
}
$Src = ($Vid -replace '_\d{8}_\d{3}$', '')
Write-Host "== VID=$Vid"

$presets = Join-Path $env:MSL_DATA "crop_presets.json"
$has = (Test-Path $presets) -and ((Get-Content $presets -Raw -Encoding UTF8 | ConvertFrom-Json).PSObject.Properties.Name -contains $Preset)
if (-not $has) {
    Run msl_tools\crop.py $Vid --preview --time $PreviewT
    Write-Host "`n== '$Preset' preset alga. Preview zurgaas khairtsgaa olood:"
    Write-Host "   python msl_tools\crop.py $Vid --box X Y W H --save-preset $Preset"
    Write-Host "   powershell -ExecutionPolicy Bypass -File msl_tools\run_nosub.ps1 -Vid $Vid -Preset $Preset"
    exit 0
}

$inter = Join-Path $env:MSL_DATA "01_interim\$Src\$Vid"
if (-not (Test-Path "$inter\crop.mp4")) {
    $c = @("--preset", $Preset); if ($Start) { $c += @("--start", $Start) }; if ($End) { $c += @("--end", $End) }
    Run msl_tools\crop.py $Vid @c
}

$sub = Join-Path $env:MSL_DATA "00_raw\$Src\$Vid\subtitles.srt"
if ((Test-Path $sub) -and -not $ForceAsr) {
    Write-Host "== YouTube hadmal oldloo, ASR algasna"
    Run msl_tools\clean_subs.py $Vid
} else {
    if (-not $NoVocals -and -not (Test-Path "$inter\vocals.wav") -and $Asr -ne "whisper") {
        Run -c "import sys; sys.path.insert(0, 'msl_tools'); from pathlib import Path; import asr; asr.separate_vocals(Path(sys.argv[1]), sys.argv[2])" "$inter\audio.wav" $Device
    }
    $v = if ($NoVocals) { "audio" } else { "vocals" }
    switch ($Asr) {
        "chimege" { Run msl_tools\chimege_asr.py $Vid --src $v --force }
        "gladia"  { Run msl_tools\gladia_asr.py $Vid --src $v --force "--words=" }
        "whisper" {
            $a = @("--model", $Model, "--device", $Device, "--force")
            if ($Hf) { $a += @("--hf", $Hf) }; if (-not $NoVocals) { $a += "--vocals" }
            Run msl_tools\asr.py $Vid @a
        }
    }
}
Run msl_tools\extract_pose.py $Vid --workers 2
if (-not ((Test-Path $sub) -and -not $ForceAsr)) { Run msl_tools\drop_nosigner.py $Vid --shift $Shift }
if ((Test-Path $sub) -and -not $ForceAsr) { Run msl_tools\make_eaf.py $Vid --shift $Shift } else { Run msl_tools\make_eaf.py $Vid --shift $Shift --srt "$inter\asr.srt" }

if ($DriveDst) {
    $m = $env:MSL_DATA; $x = @("video.mp4", "vocals.wav")
    robocopy "$m\00_raw\$Src\$Vid" "$DriveDst\00_raw\$Src\$Vid" /E /XF $x /R:2 /W:5 /NFL /NDL /NJH /NJS | Out-Null
    robocopy "$m\01_interim\$Src\$Vid" "$DriveDst\01_interim\$Src\$Vid" /E /XF $x /R:2 /W:5 /NFL /NDL /NJH /NJS | Out-Null
    robocopy "$m\02_annotations\$Src" "$DriveDst\02_annotations\$Src" "$Vid.eaf" /R:2 /W:5 /NFL /NDL /NJH /NJS | Out-Null
    Write-Host "== Drive ruu khuulsan: $DriveDst"
}
Write-Host "== Duuslaa. $Vid.eaf-g ELAN deer shalgaarai."
