/**
 * Keyboard and screen-reader help. Lists the keys implemented by the semantic
 * canvas layers (timeline tree, MIDI listbox, parameter list) and the limits of
 * the canvas projection so users are not promised behaviour the host owns.
 */
import { useI18n } from "../../i18n/I18nProvider";
import { AppDialog } from "../../ui/Dialog";
import { AppForm } from "../../ui/Field";

const SECTIONS = [
    ["a11y_help_nav_title", "a11y_help_nav_body"],
    ["a11y_help_actions_title", "a11y_help_actions_body"],
    ["a11y_help_param_title", "a11y_help_param_body"],
    ["a11y_help_announce_title", "a11y_help_announce_body"],
    ["a11y_help_limits_title", "a11y_help_limits_body"],
] as const;

export function AccessibilityHelpDialog({
    open,
    onOpenChange,
}: {
    open: boolean;
    onOpenChange: (open: boolean) => void;
}) {
    const { tf, shortcut } = useI18n();
    return (
        <AppDialog
            open={open}
            onOpenChange={onOpenChange}
            title={tf("menu_accessibility_help")}
            description={tf("a11y_help_description")}
            size="md"
            actions={[{ id: "close", label: tf("close"), onClick: () => onOpenChange(false) }]}
        >
            <AppForm>
                <div className="flex flex-col gap-3">
                    {SECTIONS.map(([title, body]) => (
                        <section key={title}>
                            <h2 className="hs-type-body font-medium">{tf(title)}</h2>
                            <p className="hs-type-caption">{shortcut(body)}</p>
                        </section>
                    ))}
                </div>
            </AppForm>
        </AppDialog>
    );
}
