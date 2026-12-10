# 用 pylda 跑完整流水线，产物写到 output_pylda，不动 output 参考结果
$ErrorActionPreference = 'Continue'
$root = 'F:\gensim-develop\LDA主题建模标准模板'
$env:PYTHONPATH = 'F:\gensim-develop'
$env:LDA_OUTPUT_DIR = Join-Path $root 'output_pylda'
$py = 'D:\Python38\python.exe'
$log = Join-Path $root 'run_pylda.log'

if (Test-Path $log) { Remove-Item $log -Force }

$steps = @(
    @{ file = '01_preprocess.py';   args = @() },
    @{ file = '02_select_k.py';     args = @('--k', '3', '--seed', '42') },
    @{ file = '03_final_model.py';  args = @('--seed', '42') },
    @{ file = '04_quality_check.py'; args = @('--seed', '42') },
    @{ file = '05_wordclouds.py';   args = @('--seed', '42') }
)

foreach ($s in $steps) {
    $t0 = Get-Date
    "$(Get-Date -Format 'HH:mm:ss') START $($s.file)" | Add-Content -Path $log -Encoding utf8
    & $py (Join-Path $root ("scripts\" + $s.file)) @($s.args) *>> $log
    $code = $LASTEXITCODE
    $sec = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
    "$(Get-Date -Format 'HH:mm:ss') END $($s.file) exit=$code ${sec}s" | Add-Content -Path $log -Encoding utf8
    if ($code -ne 0) { "ABORT at $($s.file)" | Add-Content -Path $log -Encoding utf8; break }
}
"$(Get-Date -Format 'HH:mm:ss') DONE" | Add-Content -Path $log -Encoding utf8
