# Найзын msl-data хавтаснаас зөвхөн БЭЛЭН (full.pose + .eaf хоёулаа байгаа) дугааруудыг хуулна.
# Видео, аудио хуулахгүй.
#
#   powershell -ExecutionPolicy Bypass -File copy_ready.ps1 -Src "G:\My Drive\<найзын хавтас>\msl-data" -Dst "C:\msl\msl_drives\member2\msl-data"
#   -List  гэж нэмбэл юу ч хуулахгүй, зөвхөн жагсаалт харуулна.
param(
    [Parameter(Mandatory=$true)][string]$Src,
    [Parameter(Mandatory=$true)][string]$Dst,
    [switch]$List
)
$ErrorActionPreference = "Stop"
if (-not (Test-Path "$Src\00_raw")) { throw "$Src\00_raw олдсонгүй. msl-data хавтасны замыг зөв өгнө үү." }

$rows = @()
foreach ($d in Get-ChildItem "$Src\00_raw" -Directory | ForEach-Object { Get-ChildItem $_.FullName -Directory }) {
    $vid = $d.Name; $srcName = $d.Parent.Name
    $pose = "$Src\01_interim\$srcName\$vid\pose\full.pose"
    $eaf  = "$Src\02_annotations\$srcName\$vid.eaf"
    $hasPose = Test-Path $pose; $hasEaf = Test-Path $eaf
    $rows += [pscustomobject]@{
        video_id = $vid
        pose     = if ($hasPose) { "+" } else { "-" }
        eaf      = if ($hasEaf) { "+" } else { "-" }
        eaf_edited = if ($hasEaf) { (Get-Item $eaf).LastWriteTime.ToString("yyyy-MM-dd HH:mm") } else { "" }
        ready    = $hasPose -and $hasEaf
        source   = $srcName
    }
}
$rows | Format-Table video_id, pose, eaf, eaf_edited, ready -AutoSize
$ready = $rows | Where-Object ready
Write-Host ("Бэлэн: {0} / {1} дугаар" -f $ready.Count, $rows.Count)
if ($List) { return }

$skip = @("*.mp4","*.mkv","*.webm","*.wav","*.m4a")
foreach ($r in $ready) {
    $s = $r.source; $v = $r.video_id
    robocopy "$Src\00_raw\$s\$v" "$Dst\00_raw\$s\$v" /E /XF $skip /R:2 /W:5 /NFL /NDL /NJH /NJS | Out-Null
    robocopy "$Src\01_interim\$s\$v\pose" "$Dst\01_interim\$s\$v\pose" full.pose /R:2 /W:5 /NFL /NDL /NJH /NJS | Out-Null
    robocopy "$Src\02_annotations\$s" "$Dst\02_annotations\$s" "$v.eaf" /R:2 /W:5 /NFL /NDL /NJH /NJS | Out-Null
    Write-Host "✔ $v"
}
$ready | Select-Object -ExpandProperty video_id | Out-File "$Dst\ready_videos.txt" -Encoding utf8
Write-Host "Хуулсан дугаарын жагсаалт: $Dst\ready_videos.txt"
