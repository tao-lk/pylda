# 在注入 MSVC 环境的前提下构建 wheel。
# 用法：pwsh -NoProfile -File scripts\build_wheel.ps1
# 构建用哪个解释器、哪个 numpy，决定产物属于哪一代 ABI，见 docs/PUBLISHING.md 第九节
param(
    [string]$Python = "D:\Python312\python.exe",
    [string]$Out = "dist"
)

$ErrorActionPreference = "Stop"
$vcvars = "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvarsall.bat"
if (-not (Test-Path $vcvars)) {
    throw "找不到 vcvarsall.bat，改这里的路径指向本机 Build Tools"
}

# setuptools 认不出 VS 18，必须把 vcvarsall 的结果整块搬进当前进程；
# 用 cmd /c "a && set" 的写法，变量在子 shell 里展开完毕再回读
$raw = cmd /c "call `"$vcvars`" x64 >nul 2>&1 && set"
foreach ($line in $raw) {
    $i = $line.IndexOf('=')
    if ($i -gt 0) {
        Set-Item -Path "env:$($line.Substring(0, $i))" -Value $line.Substring($i + 1)
    }
}

# D:\rtools45\usr\bin\link.exe 会抢在 MSVC 的 link 前面，必须显式前置
$env:PATH = "$env:VCToolsInstallDir\bin\Hostx64\x64;" + $env:PATH
$env:DISTUTILS_USE_SDK = "1"
$env:MSSdk = "1"

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$env:PYTHONPATH = ""
Remove-Item -Recurse -Force build -ErrorAction SilentlyContinue

& $Python -c "import numpy; print('build numpy', numpy.__version__)"
& $Python -m build --wheel --no-isolation --outdir $Out
if ($LASTEXITCODE -ne 0) { throw "构建失败，看上面的编译器输出" }

Get-ChildItem $Out -Filter *.whl | Select-Object Name, Length
