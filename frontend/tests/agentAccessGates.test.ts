/**
 * Static copy gates for the unified Agent access window.
 *
 * The default view must stay free of implementation vocabulary; the plug-in
 * dictionary, connection/client pickers, diagnostics and example prompts stay
 * deleted; all five locales must carry the same key set.
 */
import { existsSync, readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, test } from "vitest";

import { messages } from "../src/i18n/messages";

const DEFAULT_VISIBLE_KEYS = [
    "agent_access_title",
    "agent_access_description",
    "agent_access_enable",
    "agent_access_status_waiting",
    "agent_access_status_connected",
    "agent_access_status_editing",
    "agent_access_status_rendering",
    "agent_access_status_tool_waiting",
    "agent_access_status_stopping",
    "agent_access_state_readonly",
    "agent_access_state_edit",
    "agent_access_status_line",
    "agent_access_target",
    "agent_access_target_empty",
    "agent_access_permission_edit",
    "agent_access_permission_edit_document",
    "agent_access_more_permissions",
    "agent_access_permission_control",
    "agent_access_permission_overwrite",
    "agent_access_allowed_folders",
    "agent_access_allowed_folders_empty",
    "agent_access_allowed_folder_add",
    "agent_access_allowed_folder_remove",
    "agent_access_copy_config",
    "agent_access_copied",
    "agent_access_copy_failed",
    "agent_access_open_docs",
    "agent_access_docs_missing",
    "agent_access_recent_edits",
    "agent_access_undo",
    "agent_access_undo_last",
    "agent_access_advanced",
    "agent_access_loading",
    "agent_access_error",
    "agent_access_error_generic",
    "agent_access_permission_saved",
    "agent_access_permissions_failed",
    "agent_access_preferences_saved",
    "agent_access_preferences_failed",
    "agent_access_token_restarted",
    "agent_access_undo_in_daw",
    "agent_access_edit_toast_host",
    "agent_access_edit_toast_host_untitled",
    "agent_access_undo_failed",
    "agent_access_config_unavailable",
    "agent_access_copy_failed_plain",
    "agent_access_connect_title",
    "agent_access_connect_hint",
    "agent_access_connect_name",
    "agent_access_connect_local",
    "agent_access_connect_command",
    "agent_access_connect_args",
    "agent_access_connect_local_hint",
    "agent_access_connect_url",
    "agent_access_connect_auth",
    "agent_access_connect_auth_none",
    "agent_access_connect_auth_bearer",
    "agent_access_connect_url_hint",
    "agent_access_connect_auth_hint",
    "agent_access_connect_copy",
    "agent_access_connect_copy_aria",
    "agent_access_connect_copied",
    "agent_access_connect_copy_token",
    "agent_access_connect_token_copied",
    "agent_access_connect_token_unavailable",
] as const;

// These labels intentionally mirror the Agent's own visual MCP form (the
// "Bearer token" authentication option). They are not implementation jargon.
const AGENT_FORM_TOKEN_KEYS = new Set([
    "agent_access_connect_auth_bearer",
    "agent_access_connect_auth_hint",
    "agent_access_connect_copy_token",
    "agent_access_connect_token_copied",
    "agent_access_connect_token_unavailable",
]);

const REMOVED_KEYS = [
    "agent_access_connection_title",
    "agent_access_connection_mode",
    "agent_access_mode_http",
    "agent_access_mode_stdio",
    "agent_access_client",
    "agent_access_client_generic",
    "agent_access_client_cursor",
    "agent_access_client_claude",
    "agent_access_client_codex",
    "agent_access_client_generic_hint",
    "agent_access_client_cursor_hint",
    "agent_access_client_claude_hint",
    "agent_access_client_codex_hint",
    "agent_access_config_http_hint",
    "agent_access_config_stdio_hint",
    "agent_access_config_label",
    "agent_access_stdio_missing",
    "agent_access_token_rotate_hint",
    "agent_access_security_title",
    "agent_access_token_hint",
    "agent_access_token_always_on",
    "agent_access_token_plugin_note",
    "agent_access_token_rotate_plugin",
    "agent_access_startup_title",
    "agent_access_start_on_launch_hint",
    "agent_access_port_hint",
    "agent_access_diagnostics_title",
    "agent_access_guide_version",
    "agent_access_doc_path",
    "agent_access_guide_root",
    "agent_access_target_id",
    "agent_access_copy_target_id",
    "agent_access_target_id_copied",
    "agent_access_revision",
    "agent_access_view_attached",
    "agent_access_view_detached",
    "agent_access_history_local",
    "agent_access_history_host",
    "agent_access_bound_sessions",
    "agent_access_host_kind",
    "agent_access_host",
    "agent_access_pid",
    "agent_access_target_kind_capture",
    "agent_access_target_kind_ara",
    "agent_access_target_kind_project",
    "agent_access_target_details",
    "agent_access_example_prompt_label",
    "agent_access_example_prompt",
    "agent_access_example_prompt_plugin",
    "agent_access_copy_prompt",
    "agent_access_prompt_copied",
    "agent_access_permission_scope",
    "agent_access_permission_scope_project",
    "agent_access_private_output",
    "agent_access_permission_edit_hint",
    "agent_access_permission_control_hint",
    "agent_access_permission_overwrite_hint",
] as const;

const JARGON = [
    "hfs_",
    "target_id",
    "revision",
    "stdio",
    "http",
    "token",
    "endpoint",
    "capture",
    "ara",
];

describe("Agent access copy", () => {
    test("default-visible copy in every locale has no implementation vocabulary", () => {
        const offenders: string[] = [];
        for (const [locale, dictionary] of Object.entries(messages)) {
            for (const key of DEFAULT_VISIBLE_KEYS) {
                const value = (dictionary as Record<string, string>)[key] ?? "";
                const lower = value.toLowerCase();
                for (const word of JARGON) {
                    if (word === "token" && AGENT_FORM_TOKEN_KEYS.has(key)) continue;
                    if (lower.includes(word))
                        offenders.push(`${locale}.${key} contains ${word}: ${value}`);
                }
            }
        }
        expect(offenders).toEqual([]);
    });

    test("all five locales carry the same agent_access key set", () => {
        const sets = Object.values(messages).map((dictionary) =>
            Object.keys(dictionary)
                .filter((key) => key.startsWith("agent_access_"))
                .sort(),
        );
        for (const keys of sets.slice(1)) expect(keys).toEqual(sets[0]);
        expect(sets[0].length).toBeLessThan(80);
    });

    test("removed connection, client, diagnostics and example-prompt keys stay gone", () => {
        for (const dictionary of Object.values(messages)) {
            for (const key of REMOVED_KEYS) {
                expect(key in dictionary).toBe(false);
            }
        }
    });

    test("the dialog source contains no connection-mode or client picker", () => {
        const directory = join(process.cwd(), "src", "components", "layout", "agentAccess");
        const sources = [
            readFileSync(
                join(process.cwd(), "src", "components", "layout", "AgentAccessDialog.tsx"),
                "utf8",
            ),
            ...readdirSync(directory)
                .filter((name) => name.endsWith(".tsx"))
                .map((name) => readFileSync(join(directory, name), "utf8")),
        ].join("\n");
        for (const banned of [
            "AppSegmentedControl",
            "CLIENT_PRESET",
            "connectionMode",
            "agent_access_connection_mode",
            "agent_access_client",
            "agent_access_example_prompt",
            "agent_access_diagnostics",
            "stdio_config_hint",
            "app_executable",
        ]) {
            expect(sources).not.toContain(banned);
        }
    });

    test("the old plug-in-only dictionary and accessibility-help keys are gone", () => {
        for (const dictionary of Object.values(messages)) {
            const keys = Object.keys(dictionary);
            expect(keys.filter((key) => key.startsWith("plugin_mcp_"))).toEqual([]);
            expect(
                keys.filter(
                    (key) => key === "menu_accessibility_help" || key.startsWith("a11y_help_"),
                ),
            ).toEqual([]);
        }
    });

    test("the Help menu no longer offers keyboard & screen reader help", () => {
        const menuBar = readFileSync(
            join(process.cwd(), "src", "components", "layout", "MenuBar.tsx"),
            "utf8",
        );
        expect(menuBar).not.toContain("accessibility-help");
        expect(menuBar).not.toContain("AccessibilityHelpDialog");
        expect(menuBar).not.toContain("menu_accessibility_help");
        expect(menuBar).toContain('key: "keybindings"');
        expect(
            existsSync(
                join(process.cwd(), "src", "components", "layout", "AccessibilityHelpDialog.tsx"),
            ),
        ).toBe(false);
    });

    test("the computer-use guide is a shipped docs-bundle requirement", () => {
        const manifest = JSON.parse(
            readFileSync(join(process.cwd(), "..", "scripts", "release", "mcp-docs.json"), "utf8"),
        ) as { required_files: string[] };
        expect(manifest.required_files).toContain("skills/hfs-use/computer-use.md");
        expect(existsSync(join(process.cwd(), "..", "skills", "hfs-use", "computer-use.md"))).toBe(
            true,
        );
    });
});
