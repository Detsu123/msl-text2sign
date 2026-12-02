# .eaf файлуудын text_mn өгүүлбэрүүдийн нийт хугацааг тоолно.
#   powershell -ExecutionPolicy Bypass -File count_hours.ps1 -Root "C:\msl\msl_drives"
param([Parameter(Mandatory=$true)][string]$Root)
$tot = 0; $n = 0; $rows = @()
foreach ($f in Get-ChildItem $Root -Recurse -Filter *.eaf) {
    [xml]$x = Get-Content $f.FullName -Encoding UTF8
    $ts = @{}; foreach ($t in $x.ANNOTATION_DOCUMENT.TIME_ORDER.TIME_SLOT) { if ($t.TIME_VALUE) { $ts[$t.TIME_SLOT_ID] = [int]$t.TIME_VALUE } }
    $tier = $x.ANNOTATION_DOCUMENT.TIER | Where-Object { $_.TIER_ID -eq "text_mn" }
    $ms = 0; $k = 0
    foreach ($a in $tier.ANNOTATION.ALIGNABLE_ANNOTATION) {
        if ($ts.ContainsKey($a.TIME_SLOT_REF1) -and $ts.ContainsKey($a.TIME_SLOT_REF2) -and $a.ANNOTATION_VALUE.Trim()) {
            $ms += $ts[$a.TIME_SLOT_REF2] - $ts[$a.TIME_SLOT_REF1]; $k++ }
    }
    $rows += [pscustomobject]@{ video_id = $f.BaseName; sentences = $k; minutes = [math]::Round($ms / 60000, 1) }
    $tot += $ms; $n += $k
}
$rows | Sort-Object video_id | Format-Table -AutoSize
"Нийт: {0} дугаар, {1} өгүүлбэр, {2:N2} цаг" -f $rows.Count, $n, ($tot / 3600000)
