#!/usr/bin/env node
/**
 * Claude Code PreToolUse (Bash) guardrail.
 * Blocks destructive git operations and quality-gate bypasses before execution.
 * Exit 2 = block tool call and feed stderr back to the agent.
 */
import fs from 'node:fs';

let raw = '';
try {
  raw = fs.readFileSync(0, 'utf8');
} catch {
  process.exit(0);
}

let command = '';
try {
  const payload = JSON.parse(raw);
  command = String(payload?.tool_input?.command ?? '');
} catch {
  process.exit(0);
}

if (!command) process.exit(0);

const BLOCKED_PATTERNS = [
  { re: /\bgit\s+push\b/i, reason: 'git push requires explicit human execution' },
  { re: /\bpush\s+--force\b|\bpush\s+-f\b/i, reason: 'force push is forbidden' },
  { re: /\bgit\s+reset\s+--hard\b/i, reason: 'git reset --hard destroys uncommitted work' },
  { re: /\bgit\s+clean\s+-[a-z]*f/i, reason: 'git clean -f deletes untracked files' },
  { re: /\bgit\s+branch\s+-D\b/, reason: 'git branch -D force-deletes branches' },
  { re: /\bgit\s+(?:checkout|restore)\s+\.(?:\s|$)/i, reason: 'discarding all working tree changes is blocked' },
  { re: /--no-verify\b/i, reason: 'bypassing git hooks with --no-verify is forbidden' },
  { re: /\bgit\s+commit\b[^|;&]*\s-[a-zA-Z]*n\b/, reason: 'bypassing git hooks with git commit -n is forbidden' },
  { re: /\b(?:LEFTHOOK|HUSKY)\s*=\s*0\b/i, reason: 'disabling git hooks via env var is forbidden' },
  { re: /\bgit\s+config\b[^|;&]*core\.hooksPath/i, reason: 'tampering with git core.hooksPath is forbidden' },
];

for (const { re, reason } of BLOCKED_PATTERNS) {
  if (re.test(command)) {
    process.stderr.write(
      `BLOCKED: "${command}" — ${reason}. Ask the user to run this command manually if genuinely needed.\n`,
    );
    process.exit(2);
  }
}

process.exit(0);
