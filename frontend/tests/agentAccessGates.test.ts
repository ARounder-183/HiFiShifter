/**
 * Static copy gates for the unified Agent access window.
 *
 * The default view must stay free of implementation vocabulary; every locale
 * must drop the old plug-in-only dictionary; the Help menu must no longer carry
 * the keyboard & screen-reader page (it moved to hfs_get_guide(computer-use)).
 */
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, test } from "vitest";

import { messages } from "../src/i18n/messages";

const DEFAULT_VISIBLE_KEYS = [
    "agent_access_title",
    "agent_access_description",
    "agent_access_enable",
    "agent_access_status_off",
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
    "agent_access_current_project",
    "agent_access_target_empty",
    "agent_access_permission_edit",
    "agent_access_permission_edit_hint",
    "agent_access_more_permissions",
    "agent_access_permission_control",
    "agent_access_permission_control_hint",
    "agent_access_permission_overwrite",
    "agent_access_permission_overwrite_hint",
    "agent_access_allowed_folders",
    "agent_access_allowed_folders_empty",
    "agent_access_allowed_folder_add",
    "agent_access_allowed_folder_remove",
    "agent_access_private_output",
    "agent_access_permission_scope",
    "agent_access_permission_scope_project",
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
    "agent_access_status_unknown",
    "agent_access_undo_in_daw",
    "agent_access_edit_toast_host",
    "agent_access_edit_toast_host_untitled",
    "agent_access_undo_failed",
    "agent_access_config_unavailable",
    "agent_access_no_target_details",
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
                    if (lower.includes(word))
                        offenders.push(`${locale}.${key} contains ${word}: ${value}`);
                }
            }
        }
        expect(offenders).toEqual([]);
    });

    test("all five locales define the agent_access block", () => {
        for (const dictionary of Object.values(messages)) {
            const keys = Object.keys(dictionary);
            expect(keys.filter((key) => key.startsWith("agent_access_")).length).toBeGreaterThan(
                100,
            );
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
