$ErrorActionPreference = "Stop"

# Load role credentials from the configured production host without persisting
# or printing them locally. Docker Compose owns the local infrastructure; the
# API process stays on the host for fast development iteration.
$remoteCommand = 'cd /opt/flux/ai; grep -E "^(LLM_BASE_URL|LLM_MODEL|LLM_ORCHESTRATOR_MODEL|LLM_EXECUTION_MODEL|LLM_DEFAULT_API_KEY|LLM_ORCHESTRATOR_API_KEY|LLM_EXECUTION_API_KEY|LLM_TEMPERATURE|LLM_TIMEOUT_SECONDS|LLM_MAX_RETRIES|LLM_MAX_TOKENS)=" .env'
$lines = @(ssh flux-vps-ai $remoteCommand 2>$null)
$config = @{}
foreach ($line in $lines) {
    $parts = $line -split "=", 2
    if ($parts.Count -eq 2) {
        $config[$parts[0]] = $parts[1]
    }
}

$required = @(
    "LLM_BASE_URL",
    "LLM_MODEL",
    "LLM_ORCHESTRATOR_MODEL",
    "LLM_EXECUTION_MODEL",
    "LLM_DEFAULT_API_KEY",
    "LLM_ORCHESTRATOR_API_KEY",
    "LLM_EXECUTION_API_KEY"
)
foreach ($key in $required) {
    if (-not $config.ContainsKey($key) -or [string]::IsNullOrWhiteSpace($config[$key])) {
        throw "Missing production setting: $key"
    }
}

$env:LLM_BASE_URL = $config["LLM_BASE_URL"]
$env:LLM_MODEL = $config["LLM_MODEL"]
$env:LLM_ORCHESTRATOR_MODEL = $config["LLM_ORCHESTRATOR_MODEL"]
$env:LLM_EXECUTION_MODEL = $config["LLM_EXECUTION_MODEL"]
$env:LLM_DEFAULT_API_KEY = $config["LLM_DEFAULT_API_KEY"]
$env:LLM_ORCHESTRATOR_API_KEY = $config["LLM_ORCHESTRATOR_API_KEY"]
$env:LLM_EXECUTION_API_KEY = $config["LLM_EXECUTION_API_KEY"]
$env:LLM_TEMPERATURE = $config["LLM_TEMPERATURE"]
$env:LLM_TIMEOUT_SECONDS = $config["LLM_TIMEOUT_SECONDS"]
$env:LLM_MAX_RETRIES = $config["LLM_MAX_RETRIES"]
$env:LLM_MAX_TOKENS = $config["LLM_MAX_TOKENS"]
$env:LLM_ENABLE_FALLBACK = "false"

$repoRoot = Split-Path -Parent $PSScriptRoot
$envFile = Join-Path $repoRoot ".env"
$portConfig = @{}
foreach ($line in (Get-Content $envFile -ErrorAction Stop)) {
    if ($line -match "^(AI_(POSTGRES|REDIS|QDRANT)_HOST_PORT)=(\d+)$") {
        $portConfig[$Matches[1]] = $Matches[3]
    }
}

$postgresPort = if ($portConfig.ContainsKey("AI_POSTGRES_HOST_PORT")) { $portConfig["AI_POSTGRES_HOST_PORT"] } else { "18532" }
$redisPort = if ($portConfig.ContainsKey("AI_REDIS_HOST_PORT")) { $portConfig["AI_REDIS_HOST_PORT"] } else { "18679" }
$qdrantPort = if ($portConfig.ContainsKey("AI_QDRANT_HOST_PORT")) { $portConfig["AI_QDRANT_HOST_PORT"] } else { "18633" }
$env:REDIS_URL = "redis://127.0.0.1:$redisPort"
$env:REDIS_CACHE_URL = "redis://127.0.0.1:$redisPort"
$env:QDRANT_URL = "http://127.0.0.1:$qdrantPort"
$env:DATABASE_URL = "postgresql://ai_user:ai_password@127.0.0.1:$postgresPort/ai_db"
$env:PG_POOL_MIN_SIZE = "1"
$env:PG_POOL_MAX_SIZE = "8"

$python = Join-Path $repoRoot ".venv\Scripts\python.exe"
$serverCode = "import asyncio,uvicorn; config=uvicorn.Config('ai.main:app',host='0.0.0.0',port=18420,log_level='info'); server=uvicorn.Server(config); asyncio.Runner(loop_factory=asyncio.SelectorEventLoop).run(server.serve())"
& $python -c $serverCode
