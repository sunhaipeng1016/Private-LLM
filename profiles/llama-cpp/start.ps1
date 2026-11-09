# 启动 llama-server（Windows PowerShell）。
# 从仓库根目录运行：powershell -ExecutionPolicy Bypass -File profiles/llama-cpp/start.ps1
$ErrorActionPreference = 'Stop'

$Root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Config = Join-Path $Root 'config.env'
if (-not (Test-Path $Config)) {
    throw "缺少 config.env，请复制 config.env.example 为 config.env 并填写"
}

$cfg = @{}
foreach ($line in (Get-Content -Encoding UTF8 $Config)) {
    $trimmed = $line.Trim()
    if ($trimmed -and -not $trimmed.StartsWith('#') -and $trimmed.Contains('=')) {
        $idx = $trimmed.IndexOf('=')
        $cfg[$trimmed.Substring(0, $idx).Trim()] = $trimmed.Substring($idx + 1).Trim()
    }
}
function Cfg([string]$key, [string]$fallback) {
    if ($cfg.ContainsKey($key) -and $cfg[$key]) { return $cfg[$key] }
    return $fallback
}

$server = Cfg 'LLAMA_SERVER' ''
$model  = Cfg 'MODEL_GGUF' ''
if (-not $server) { throw 'config.env 未配置 LLAMA_SERVER' }
if (-not $model)  { throw 'config.env 未配置 MODEL_GGUF' }

# Windows 预编译包里是 .exe，自动补齐
if (-not (Test-Path $server) -and (Test-Path "$server.exe")) {
    $server = "$server.exe"
}
if (-not (Test-Path $server)) {
    throw "llama-server 不存在：$server`n先执行 python scripts/setup_llama_cpp.py"
}
if (-not (Test-Path $model)) {
    throw "模型文件不存在：$model`n先执行 python scripts/download_model.py --source gguf"
}

$serverArgs = @(
    '-m', $model,
    '--alias', (Cfg 'MODEL_ALIAS' 'cs-judge'),
    '--host',  (Cfg 'HOST' '127.0.0.1'),
    '--port',  (Cfg 'PORT' '8080'),
    '-c',      (Cfg 'CTX_SIZE' '2048'),
    '-np',     (Cfg 'N_PARALLEL' '4'),
    '-ngl',    (Cfg 'N_GPU_LAYERS' '0'),
    # 使用模型自带的 chat template，保证 Qwen 的对话格式正确
    '--jinja'
)
$apiKey = Cfg 'API_KEY' ''
if ($apiKey) { $serverArgs += @('--api-key', $apiKey) }

Write-Host "llama-server 启动中：$($serverArgs -join ' ')"
Write-Host "健康检查：curl http://$(Cfg 'HOST' '127.0.0.1'):$(Cfg 'PORT' '8080')/health"
& $server @serverArgs
