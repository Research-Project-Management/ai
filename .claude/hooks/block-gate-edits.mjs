#!/usr/bin/env node
/**
 * Claude Code PreToolUse (Edit|Write) guardrail.
 * Blocks direct edits to quality-gate configs, baselines, CI workflows, and guardrail hooks.
 * Exit 2 = block tool call and feed stderr back to the agent.
 */
import fs from 'node:fs';

let raw = '';
try {
  raw = fs.readFileSync(0, 'utf8');
} catch {
  process.exit(0);
}

let filePath = '';
try {
  const payload = JSON.parse(raw);
  filePath = String(
    payload?.tool_input?.file_path ??
      payload?.tool_input?.path ??
      '',
  );
} catch {
  process.exit(0);
}

if (!filePath) process.exit(0);

const normalized = filePath.replace(/\\/g, '/');

const PROTECTED_PATTERNS = [
  /(?:^|\/)lefthook\.yml$/i,
  /(?:^|\/)\.oxlintrc(?:\.[^/]+)?\.json$/i,
  /(?:^|\/)eslint\.config\.mjs$/i,
  /(?:^|\/)\.dependency-cruiser(?:-known-violations)?\.(?:js|json)$/i,
  /(?:^|\/)\.jscpd\.json$/i,
  /(?:^|\/)scripts\/gates\//i,
  /(?:^|\/)\.github\/workflows\//i,
  /(?:^|\/)\.github\/CODEOWNERS$/i,
  /(?:^|\/)test\/quarantine\.json$/i,
  /(?:^|\/)(?:AGENTS|CLAUDE)\.md$/i,
  /(?:^|\/)\.claude\/(?:settings\.json|hooks\/)/i,
  /(?:^|\/)\.githooks\//i,
];

for (const re of PROTECTED_PATTERNS) {
  if (re.test(normalized)) {
    process.stderr.write(
      `BLOCKED: "${filePath}" is a protected quality-gate or agent-guardrail file. Fix the underlying code instead of weakening the gate, or ask the user to edit it.\n`,
    );
    process.exit(2);
  }
}

process.exit(0);
