$ErrorActionPreference = "Stop"

# Load role credentials from the configured production host without persisting
# or printing them locally. Local infrastructure remains on the dev ports.
$remoteCommand = 'cd /opt/flux/ai; grep -E "^(LLM_BASE_URL|LLM_MODEL|LLM_ORCHESTRATOR_MODEL|LLM_AGENT_MODEL|LLM_DEFAULT_API_KEY|LLM_ORCHESTRATOR_API_KEY|LLM_EXECUTION_API_KEY|LLM_TEMPERATURE|LLM_TIMEOUT_SECONDS|LLM_MAX_RETRIES|LLM_MAX_TOKENS)=" .env'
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
    "LLM_AGENT_MODEL",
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
$env:LLM_EXECUTION_MODEL = $config["LLM_AGENT_MODEL"]
$env:LLM_DEFAULT_API_KEY = $config["LLM_DEFAULT_API_KEY"]
$env:LLM_ORCHESTRATOR_API_KEY = $config["LLM_ORCHESTRATOR_API_KEY"]
$env:LLM_EXECUTION_API_KEY = $config["LLM_EXECUTION_API_KEY"]
$env:LLM_TEMPERATURE = $config["LLM_TEMPERATURE"]
$env:LLM_TIMEOUT_SECONDS = $config["LLM_TIMEOUT_SECONDS"]
$env:LLM_MAX_RETRIES = $config["LLM_MAX_RETRIES"]
$env:LLM_MAX_TOKENS = $config["LLM_MAX_TOKENS"]
$env:LLM_ENABLE_FALLBACK = "false"

$env:REDIS_URL = "redis://127.0.0.1:18679"
$env:REDIS_CACHE_URL = "redis://127.0.0.1:18679"
$env:QDRANT_URL = "http://127.0.0.1:18633"
$env:DATABASE_URL = "postgresql://ai_user:ai_password@127.0.0.1:18543/ai_db"

$repoRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repoRoot ".venv\Scripts\python.exe"
$serverCode = "import asyncio,uvicorn; config=uvicorn.Config('ai.main:app',host='0.0.0.0',port=18420,log_level='info'); server=uvicorn.Server(config); asyncio.Runner(loop_factory=asyncio.SelectorEventLoop).run(server.serve())"
& $python -c $serverCode
