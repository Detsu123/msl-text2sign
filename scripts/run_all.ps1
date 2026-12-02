# Бүх сургалтыг дараалан ажиллуулна (шөнөжин). msl_model хавтсаас ажиллуулна:
#   cd <...>\msl_model
#   powershell -ExecutionPolicy Bypass -File run_all.ps1
# Алдаа гарвал зогсоно. Дахин ажиллуулахдаа дууссан алхмуудыг $skip-д нэмж алгасна.
$cfg  = "configs\run1_9h.yaml"
$skip = @()          # жишээ: @("prepare","vq")
$steps = [ordered]@{
  prepare   = @("prepare.py",       "--set", "lag_shift=[0,0]")
  vq        = @("train_vq.py",       "--set", "vq.batch=128", "vq.steps=30000")
  tokenize  = @("tokenize_poses.py")
  backtrans = @("train_backtrans.py","--set", "backtrans.batch=8", "backtrans.steps=10000")
  t2t       = @("train_t2t.py",      "--set", "t2t.batch=16", "t2t.steps=20000", "t2t.dict_steps=2000")
  baseline  = @("train_baseline.py", "--set", "baseline.batch=16", "baseline.steps=10000")
  evaluate  = @("evaluate.py",       "--beam", "4")
}
$log = "run_all_times.txt"
foreach ($name in $steps.Keys) {
  if ($skip -contains $name) { continue }
  $a = $steps[$name]
  $t0 = Get-Date
  "[$($t0.ToString('MM-dd HH:mm'))] START $name" | Tee-Object -FilePath $log -Append
  & python $a[0] --config $cfg @($a | Select-Object -Skip 1)
  if ($LASTEXITCODE -ne 0) { "!!! $name алдаатай дууслаа (код $LASTEXITCODE)" | Tee-Object -FilePath $log -Append; exit 1 }
  $m = [math]::Round(((Get-Date) - $t0).TotalMinutes)
  "[$((Get-Date).ToString('MM-dd HH:mm'))] DONE  $name ($m мин)" | Tee-Object -FilePath $log -Append
}
"Бүгд дууслаа. results.md-ээ шалгаарай." | Tee-Object -FilePath $log -Append
