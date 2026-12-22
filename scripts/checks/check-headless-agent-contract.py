#!/usr/bin/env python3
"""Static contract gate for the headless agent self-description surface."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
failures: list[str] = []


def read(relative: str) -> str:
    path = ROOT / relative
    try:
        return path.read_text(encoding="utf-8")
    except OSError as error:
        failures.append(f"cannot read {relative}: {error}")
        return ""


def require(text: str, needle: str, message: str) -> None:
    if needle not in text:
        failures.append(message)


def forbid(text: str, needle: str, message: str) -> None:
    if needle in text:
        failures.append(message)


def require_file(relative: str) -> None:
    if not (ROOT / relative).is_file():
        failures.append(f"missing file {relative}")


guide = read("backend/hifishifter-mcp-contract/src/guide.rs")
require(guide, 'include_str!("../../../docs/headless-agent-protocol.md")', "guide.rs does not embed docs/headless-agent-protocol.md")
require(guide, 'topic: "agent"', "guide.rs has no agent topic")
require(guide, 'title: "Headless Agent Protocol"', "guide.rs agent title is not set")
agent_at = guide.find('topic: "agent"')
start_at = guide.find('topic: "start"')
if agent_at < 0 or start_at < 0 or agent_at > start_at:
    failures.append("the agent guide must be registered before start (first in hfs guide)")

server = read("backend/hifishifter-mcp/src/server.rs")
require(server, "instructions_for_surface", "server.rs has no per-surface instructions helper")
require(server, 'hfs_get_guide(topic=\\"agent\\")', "headless MCP instructions do not point at the agent topic")
require(server, "details.reason", "headless MCP instructions do not mention details.reason")
require(server, "details.remedies", "headless MCP instructions do not mention details.remedies")

describe = read("backend/hifishifter-headless/src/describe.rs")
require(describe, "AgentContract::current()", "describe.rs does not emit agent_contract")
require(describe, "guide_topics", "describe.rs does not expose guide_topics")
require(describe, "inspect_hints_for(name)", "operation details do not include inspect hints")
require(describe, "operation_error_details", "describe.rs has no namespace error details")
require(describe, "reachable_defs(", "describe operation details do not close over reachable $defs")
require(describe, '"wait-ready"', "describe command_details lacks wait-ready")
require(describe, "capabilities", "describe.rs does not advertise the capabilities command")

hfs = read("backend/hifishifter-headless/src/bin/hfs.rs")
require(hfs, "PreflightReport::passed(1)", "hfs edit --dry-run success has no preflight report")
require(hfs, "Command::Capabilities", "hfs has no capabilities command handler")
require(hfs, "operation_error_details(&operation)", "describe operation errors do not use actionable details")

batch = read("backend/hifishifter-headless/src/batch.rs")
require(batch, "hifishifter_editor_service::draft::apply", "batch preflight does not call the real draft planner")
require(batch, "PreflightReport::new", "batch check does not emit a preflight report")
require(batch, "unverified_steps", "batch check has no unverified steps")

require_file("docs/headless-agent-protocol.md")
protocol = read("docs/headless-agent-protocol.md")
protocol_lines = len(protocol.splitlines())
if not 80 <= protocol_lines <= 150:
    failures.append(f"agent protocol should stay short (80-150 lines), found {protocol_lines}")
for token in ("semantic_preflight", "details.remedies", "insert_operations_before", "incomplete"):
    require(protocol, token, f"agent protocol lacks {token}")
for recipe in ("flatten_to_note", "target_midi", "compose_enabled", "C4"):
    if recipe in protocol:
        failures.append(f"agent protocol must not contain task-recipe token {recipe}")

manual = read("docs/headless-cli.md")
for token in ("hfs guide agent", "hfs capabilities", "preflight.verdict", "incomplete"):
    require(manual, token, f"headless manual lacks {token}")

schema_path = ROOT / "docs/schemas/mcp-tools.schema.json"
try:
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
except (OSError, json.JSONDecodeError) as error:
    failures.append(f"cannot load mcp-tools.schema.json: {error}")
    schema = {}
for key in ("agent_contract", "remedy", "inspect_hint", "preflight"):
    if key not in schema:
        failures.append(f"mcp-tools.schema.json is missing {key}")
agent_schema = schema.get("agent_contract", {})
if agent_schema.get("type") != "object":
    failures.append("agent_contract schema is not an object")
for field in ("contract_version", "guide", "workflow", "failure", "preflight"):
    if field not in (agent_schema.get("properties") or {}):
        failures.append(f"agent_contract schema lacks {field}")
remedy_schema = schema.get("remedy", {})
for field in ("id", "kind", "operation_index", "summary", "operations", "argument_path", "suggested_value"):
    if field not in (remedy_schema.get("properties") or {}):
        failures.append(f"remedy schema lacks {field}")
preflight_schema = schema.get("preflight", {})
for field in ("mode", "verdict", "action", "checked_steps", "unverified_steps"):
    if field not in (preflight_schema.get("properties") or {}):
        failures.append(f"preflight schema lacks {field}")
preflight_action = (preflight_schema.get("properties") or {}).get("action") or {}
if preflight_action.get("$ref") != "#/$defs/PreflightAction":
    failures.append("preflight.action must reference #/$defs/PreflightAction")
else:
    action_def = (preflight_schema.get("$defs") or {}).get("PreflightAction") or {}
    action_values = {
        branch.get("const") for branch in action_def.get("oneOf", []) if isinstance(branch, dict)
    }
    for value in ("execute", "execute_and_verify", "fix_first"):
        if value not in action_values:
            failures.append(f"PreflightAction schema lacks {value}")
error_enum = (schema.get("error_codes") or {}).get("enum") or []
for code in ("PREFLIGHT_BLOCKED", "PREFLIGHT_INCOMPLETE"):
    if code not in error_enum:
        failures.append(f"error_codes enum lacks {code}")


def collect_refs(value, out):
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "$ref" and isinstance(item, str):
                out.append(item)
            else:
                collect_refs(item, out)
    elif isinstance(value, list):
        for item in value:
            collect_refs(item, out)


for tool_name, tool_schema in (schema.get("tools") or {}).items():
    refs: list[str] = []
    collect_refs(tool_schema, refs)
    for ref in refs:
        if not ref.startswith("#/$defs/") or ref.split("/")[-1] not in (tool_schema.get("$defs") or {}):
            failures.append(f"{tool_name} has an unresolvable $ref {ref}")

locales = ("zh-CN", "zh-TW", "en-US", "ja-JP", "ko-KR")
catalogs: dict[str, dict] = {}
for locale in locales:
    path = ROOT / f"backend/hifishifter-headless/locales/{locale}.json"
    try:
        catalog = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        failures.append(f"cannot load {locale} CLI locale: {error}")
        continue
    catalogs[locale] = catalog
    require(catalog.get("cli.app.long_about", ""), "hfs guide agent", f"{locale} --help does not point at hfs guide agent")
    for key in ("cli.cmd.capabilities.about", "cli.capabilities.arg.project", "cli.capabilities.arg.track", "cli.capabilities.arg.summary", "cli.describe.summary.capabilities", "cli.hint.operation_name_is_tool", "cli.hint.unknown_operation", "cli.hint.unknown_query_kind", "cli.cmd.wait_ready.about", "cli.wait_ready.arg.target", "cli.describe.summary.wait_ready", "cli.hint.analysis_pending_wait_ready"):
        if not str(catalog.get(key, "")).strip():
            failures.append(f"{locale} CLI locale lacks non-empty {key}")
if catalogs:
    first_keys = set(next(iter(catalogs.values())).keys())
    for locale, catalog in catalogs.items():
        if set(catalog) != first_keys:
            failures.append(f"{locale} CLI locale key set differs from the others")

docs_manifest = {}
try:
    docs_manifest = json.loads(read("scripts/release/mcp-docs.json"))
except json.JSONDecodeError as error:
    failures.append(f"mcp-docs.json is invalid: {error}")
items = docs_manifest.get("items", [])
if not any(item.get("source") == "docs/headless-agent-protocol.md" for item in items if isinstance(item, dict)):
    failures.append("mcp-docs.json does not bundle docs/headless-agent-protocol.md")
if "docs/headless-agent-protocol.md" not in docs_manifest.get("required_files", []):
    failures.append("mcp-docs.json does not require docs/headless-agent-protocol.md")

tauri = read("backend/src-tauri/tauri.conf.json")
require(tauri, "../../docs/headless-agent-protocol.md", "tauri.conf.json does not bundle the agent protocol")
arm64 = read("backend/src-tauri/tauri.conf.windows-arm64.json")
# The CLI directory is on PATH: docs there would become command names and PATH-scanning
# agents' reading targets. The App payload (tauri.conf.json + mcp-docs.json) carries them.
forbid(arm64, "bin/AGENT.md", "arm64 config ships AGENT.md in the PATH-visible CLI directory")
forbid(arm64, "bin/docs/headless-cli.md", "arm64 config ships the CLI manual in the PATH-visible CLI directory")
forbid(arm64, "bin/skills/hfs-use", "arm64 config ships the skill in the PATH-visible CLI directory")
build_ps1 = read("scripts/build/build.ps1")
forbid(build_ps1, "headless\\AGENT.md", "build.ps1 stages AGENT.md in the PATH-visible CLI payload")
forbid(build_ps1, "headless\\docs\\headless-cli.md", "build.ps1 stages the CLI manual in the PATH-visible CLI payload")
forbid(build_ps1, "headless\\skills\\hfs-use", "build.ps1 stages the skill in the PATH-visible CLI payload")
nsi = read("scripts/release/merged-installer.nsi")
require(nsi, "AGENT.md", "merged-installer.nsi does not clean up AGENT.md")
require(nsi, "docs\\headless-cli.md", "merged-installer.nsi does not clean up the CLI manual")
arm64_hook = read("scripts/release/windows-arm64-headless-hook.nsh")
require(arm64_hook, "AGENT.md", "arm64 hook does not clean up AGENT.md when the CLI is declined")
require(arm64_hook, "docs\\headless-cli.md", "arm64 hook does not clean up the CLI manual when the CLI is declined")

if failures:
    print("headless agent contract gate FAILED:")
    for failure in failures:
        print(f"  - {failure}")
    sys.exit(1)

print(
    "Headless agent contract gate OK: agent guide first, describe/schema fields, five locales, "
    "CLI/App packaging and installer cleanup are wired"
)
