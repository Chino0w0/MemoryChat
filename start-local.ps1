param(
    [switch]$NoBrowser,
    [int]$BackendPort = 8000,
    [int]$FrontendPort = 5173
)

$ErrorActionPreference = "Stop"

$Root = $PSScriptRoot
$BackendDir = Join-Path $Root "backend"
$FrontendDir = Join-Path $Root "frontend"
$BackendUrl = "http://127.0.0.1:$BackendPort"
$HealthUrl = "$BackendUrl/api/health"
$FrontendUrl = "http://127.0.0.1:$FrontendPort"

function Test-HttpReady([string]$Url) {
    try {
        $resp = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 2 -ErrorAction Stop
        return ($resp.StatusCode -ge 200 -and $resp.StatusCode -lt 500)
    } catch {
        return $false
    }
}

Write-Host "==========================================" -ForegroundColor Cyan
Write-Host "  MemoryChat Local Deployment Launcher" -ForegroundColor Cyan
Write-Host "==========================================" -ForegroundColor Cyan
Write-Host "Project Root : $Root"

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    throw "未找到 python，请先确认已安装 Python 3.11+ 并加入 PATH。"
}
if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
    throw "未找到 npm，请先确认已安装 Node.js 18+ 并加入 PATH。"
}

# 1. Start Backend (FastAPI + SQLite v3 + Local BGE + MemoryGate)
if (Test-HttpReady $HealthUrl) {
    Write-Host "[Backend] 已在 $BackendUrl 运行，跳过重复启动。" -ForegroundColor Yellow
} else {
    Write-Host "[Backend] 正在启动 FastAPI ($BackendUrl)..." -ForegroundColor Green
    $backendCmd = "Set-Location -LiteralPath '$BackendDir'; `$Host.UI.RawUI.WindowTitle = 'MemoryChat Backend :$BackendPort'; python -B -m uvicorn main:app --host 127.0.0.1 --port $BackendPort"
    Start-Process -FilePath "powershell.exe" -ArgumentList @("-NoExit", "-ExecutionPolicy", "Bypass", "-Command", $backendCmd) | Out-Null

    $ready = $false
    for ($i = 0; $i -lt 30; $i++) {
        Start-Sleep -Seconds 1
        if (Test-HttpReady $HealthUrl) {
            $ready = $true
            break
        }
    }
    if (-not $ready) {
        Write-Warning "[Backend] 等待 30 秒后尚未响应 $HealthUrl，请查看新弹出的 Backend 窗口日志。"
    }
}

try {
    $health = Invoke-RestMethod -Uri $HealthUrl -TimeoutSec 3 -ErrorAction Stop
    Write-Host ("[Backend] 健康检查通过 | DB v{0} writable={1} | Embedding={2} | Gate={3} ({4})" -f `
        $health.storage.schema_version,
        $health.storage.writable,
        $health.embedding.backend,
        $health.memory_gate.active_backend,
        (($health.memory_gate.available_backends) -join "/")) -ForegroundColor Green
} catch {
    Write-Warning "[Backend] 暂未读取到 /api/health JSON，请检查 Backend 窗口。"
}

# 2. Start Frontend (React + Vite)
if (Test-HttpReady $FrontendUrl) {
    Write-Host "[Frontend] 已在 $FrontendUrl 运行，跳过重复启动。" -ForegroundColor Yellow
} else {
    if (-not (Test-Path (Join-Path $FrontendDir "node_modules"))) {
        Write-Host "[Frontend] 首次运行，正在执行 npm ci..." -ForegroundColor Yellow
        Push-Location $FrontendDir
        try { npm ci } finally { Pop-Location }
    }
    Write-Host "[Frontend] 正在启动 Vite 开发服务器 ($FrontendUrl)..." -ForegroundColor Green
    $frontendCmd = "Set-Location -LiteralPath '$FrontendDir'; `$Host.UI.RawUI.WindowTitle = 'MemoryChat Frontend :$FrontendPort'; npm run dev -- --host 127.0.0.1 --port $FrontendPort"
    Start-Process -FilePath "powershell.exe" -ArgumentList @("-NoExit", "-ExecutionPolicy", "Bypass", "-Command", $frontendCmd) | Out-Null

    $frontReady = $false
    for ($i = 0; $i -lt 20; $i++) {
        Start-Sleep -Seconds 1
        if (Test-HttpReady $FrontendUrl) {
            $frontReady = $true
            break
        }
    }
    if (-not $frontReady) {
        Write-Warning "[Frontend] 等待 20 秒后尚未响应 $FrontendUrl，请查看新弹出的 Frontend 窗口日志。"
    } else {
        Write-Host "[Frontend] 前端已就绪：$FrontendUrl" -ForegroundColor Green
    }
}

if (-not $NoBrowser) {
    Start-Process $FrontendUrl
}

Write-Host ""
Write-Host "访问地址：$FrontendUrl" -ForegroundColor Cyan
Write-Host "后端健康检查：$HealthUrl" -ForegroundColor Cyan
Write-Host "停止服务：直接关闭新弹出的 Backend / Frontend 两个终端窗口即可。" -ForegroundColor DarkGray
