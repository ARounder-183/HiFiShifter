// Uninstall HiFiShifter — the macOS uninstaller.
//
// [Why this is an app and not a pkg] Installer.app owns the "Install" title prefix, the
// "Standard Install" page, the Install button and the Installation Type sidebar. A
// Distribution XML has no field for any of them, so an uninstaller pkg is an installer that
// deletes things. This app owns every word on screen and still calls uninstall.sh — the one
// removal engine — through the standard macOS administrator prompt.
//
// [Why every visible string is looked up by key] The five Localizable.strings tables in
// Contents/Resources are generated from frontend/src/i18n/*.ts by build-macos-pkg.mjs, the
// same catalog the pkg wizard reads. Nothing in this file is a second copy of a translation.
//
// [Why the strings are warmed up at launch] uninstall.sh deletes this bundle (last) while the
// app is still running. A lazy NSLocalizedString lookup after that would read from a bundle
// that is no longer on disk and show the raw key.

import AppKit
import Darwin

enum UninstallerStrings {
    static let welcomeTitle = NSLocalizedString("installer_macos_uninstall_welcome_title", comment: "")
    static let welcomeBody = NSLocalizedString("installer_macos_uninstall_welcome_body", comment: "")
    static let readmeTitle = NSLocalizedString("installer_macos_uninstall_readme_title", comment: "")
    static let readmeBody = NSLocalizedString("installer_macos_uninstall_readme_body", comment: "")
    static let conclusionTitle = NSLocalizedString("installer_macos_uninstall_conclusion_title", comment: "")
    static let conclusionBody = NSLocalizedString("installer_macos_uninstall_conclusion_body", comment: "")
    static let uninstall = NSLocalizedString("installer_macos_uninstaller_app_uninstall", comment: "")
    static let cancel = NSLocalizedString("installer_macos_uninstaller_app_cancel", comment: "")
    static let quit = NSLocalizedString("installer_macos_uninstaller_app_quit", comment: "")
    static let progress = NSLocalizedString("installer_macos_uninstaller_app_progress", comment: "")
    static let failedTitle = NSLocalizedString("installer_macos_uninstaller_app_failed_title", comment: "")
    static let failedBody = NSLocalizedString("installer_macos_uninstaller_app_failed_body", comment: "")
    static let failedLog = NSLocalizedString("installer_macos_uninstaller_app_failed_log", comment: "")
    static let notInstalled = NSLocalizedString("installer_macos_uninstaller_app_not_installed", comment: "")
    static let running = NSLocalizedString("installer_macos_uninstaller_app_running", comment: "")

    /// Force every static lookup while the bundle still exists. See the file header.
    static func warmUp() {
        _ = (welcomeTitle, welcomeBody, readmeTitle, readmeBody, conclusionTitle, conclusionBody)
        _ = (uninstall, cancel, quit, progress, failedTitle, failedBody, failedLog)
        _ = (notInstalled, running)
    }
}

final class UninstallerController: NSObject, NSWindowDelegate {
    private static let bundleID = "com.arounder.hifishifter"
    private static let installedPaths = [
        "/Applications/HiFiShifter.app",
        "/Library/Application Support/HiFiShifter",
        "/Library/Audio/Plug-Ins/VST3/HiFiShifter.vst3",
        "/Library/Audio/Plug-Ins/CLAP/HiFiShifter.clap",
    ]
    private static let labelWidth: CGFloat = 552

    private let window: NSWindow
    private let content = NSView()
    private var stack: NSStackView?
    private(set) var didFail = false

    override init() {
        window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 600, height: 480),
            styleMask: [.titled, .closable, .miniaturizable],
            backing: .buffered,
            defer: false
        )
        super.init()
        window.title = UninstallerStrings.welcomeTitle
        window.isReleasedWhenClosed = false
        window.delegate = self
        window.contentView = content
        window.center()
    }

    func start() {
        if !UninstallerController.isInstalled() {
            showMessage(UninstallerStrings.notInstalled)
        } else if UninstallerController.isRunning() {
            showMessage(UninstallerStrings.running)
        } else {
            showIntro()
        }
        window.makeKeyAndOrderFront(nil)
    }

    // MARK: - Screens

    private func showIntro() {
        let cancel = NSButton(title: UninstallerStrings.cancel, target: self, action: #selector(cancelPressed))
        cancel.bezelStyle = .rounded
        cancel.keyEquivalent = "\r"

        let uninstall = NSButton(title: UninstallerStrings.uninstall, target: self, action: #selector(uninstallPressed))
        uninstall.bezelStyle = .rounded
        uninstall.hasDestructiveAction = true

        install([
            heading(UninstallerStrings.welcomeTitle),
            body(UninstallerStrings.welcomeBody),
            subheading(UninstallerStrings.readmeTitle),
            list(bulleted(UninstallerStrings.readmeBody)),
            buttonRow([cancel, uninstall]),
        ])
    }

    private func showProgress() {
        install([
            heading(UninstallerStrings.welcomeTitle),
            body(UninstallerStrings.progress),
        ])
        window.displayIfNeeded()
    }

    private func showDone() {
        let quit = NSButton(title: UninstallerStrings.quit, target: self, action: #selector(quitPressed))
        quit.bezelStyle = .rounded
        quit.keyEquivalent = "\r"
        install([
            heading(UninstallerStrings.conclusionTitle),
            body(UninstallerStrings.conclusionBody),
            buttonRow([quit]),
        ])
    }

    private func showFailure(logPath: String?) {
        didFail = true
        let quit = NSButton(title: UninstallerStrings.quit, target: self, action: #selector(quitPressed))
        quit.bezelStyle = .rounded
        quit.keyEquivalent = "\r"
        var views: [NSView] = [
            heading(UninstallerStrings.failedTitle),
            body(UninstallerStrings.failedBody),
        ]
        if let logPath = logPath {
            let line = UninstallerStrings.failedLog.replacingOccurrences(of: "{path}", with: logPath)
            let field = NSTextField(wrappingLabelWithString: line)
            field.font = NSFont.monospacedSystemFont(ofSize: 11, weight: .regular)
            field.textColor = .secondaryLabelColor
            field.isSelectable = true
            field.translatesAutoresizingMaskIntoConstraints = false
            field.widthAnchor.constraint(equalToConstant: UninstallerController.labelWidth).isActive = true
            views.append(field)
        }
        views.append(buttonRow([quit]))
        install(views)
    }

    private func showMessage(_ text: String) {
        let quit = NSButton(title: UninstallerStrings.quit, target: self, action: #selector(quitPressed))
        quit.bezelStyle = .rounded
        quit.keyEquivalent = "\r"
        install([
            heading(UninstallerStrings.welcomeTitle),
            body(text),
            buttonRow([quit]),
        ])
    }

    // MARK: - Layout helpers

    private func install(_ views: [NSView]) {
        stack?.removeFromSuperview()
        let stack = NSStackView()
        stack.orientation = .vertical
        stack.alignment = .leading
        stack.spacing = 12
        stack.translatesAutoresizingMaskIntoConstraints = false
        for view in views { stack.addArrangedSubview(view) }
        content.addSubview(stack)
        NSLayoutConstraint.activate([
            stack.leadingAnchor.constraint(equalTo: content.leadingAnchor, constant: 24),
            stack.topAnchor.constraint(equalTo: content.topAnchor, constant: 24),
            stack.widthAnchor.constraint(equalToConstant: UninstallerController.labelWidth),
        ])
        self.stack = stack
        content.layoutSubtreeIfNeeded()
        let height = stack.fittingSize.height + 48
        window.setContentSize(NSSize(width: 600, height: max(360, height)))
        window.center()
    }

    private func heading(_ text: String) -> NSTextField {
        label(text, font: .systemFont(ofSize: 22, weight: .semibold))
    }

    private func subheading(_ text: String) -> NSTextField {
        label(text, font: .systemFont(ofSize: 13, weight: .semibold))
    }

    private func body(_ text: String) -> NSTextField {
        label(text, font: .systemFont(ofSize: 13))
    }

    private func list(_ text: String) -> NSTextField {
        label(text, font: .systemFont(ofSize: 12), color: .secondaryLabelColor)
    }

    private func label(_ text: String, font: NSFont, color: NSColor = .labelColor) -> NSTextField {
        let field = NSTextField(wrappingLabelWithString: text)
        field.font = font
        field.textColor = color
        field.maximumNumberOfLines = 0
        field.translatesAutoresizingMaskIntoConstraints = false
        field.widthAnchor.constraint(equalToConstant: UninstallerController.labelWidth).isActive = true
        return field
    }

    private func buttonRow(_ buttons: [NSButton]) -> NSStackView {
        let row = NSStackView()
        row.orientation = .horizontal
        row.alignment = .centerY
        row.spacing = 12
        row.translatesAutoresizingMaskIntoConstraints = false
        row.widthAnchor.constraint(equalToConstant: UninstallerController.labelWidth).isActive = true
        for button in buttons { row.addView(button, in: .trailing) }
        return row
    }

    private func bulleted(_ text: String) -> String {
        text.split(separator: "\n", omittingEmptySubsequences: true)
            .map { "• " + String($0) }
            .joined(separator: "\n")
    }

    // MARK: - Actions

    @objc private func cancelPressed() {
        NSApp.terminate(nil)
    }

    @objc private func quitPressed() {
        if didFail { exit(1) }
        NSApp.terminate(nil)
    }

    @objc private func uninstallPressed() {
        showProgress()
        // Let the progress screen draw before NSAppleScript blocks the main thread while the
        // administrator prompt is up.
        DispatchQueue.main.async { [weak self] in self?.runUninstall() }
    }

    private func runUninstall() {
        guard let scriptURL = Bundle.main.url(forResource: "uninstall", withExtension: "sh") else {
            showFailure(logPath: nil)
            return
        }
        let logURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("HiFiShifter-uninstall.log")
        let source = [
            "set scriptPath to " + appleScriptLiteral(scriptURL.path),
            "set logPath to " + appleScriptLiteral(logURL.path),
            "do shell script \"/bin/bash \" & quoted form of scriptPath & \" > \" & quoted form of logPath & \" 2>&1\" with administrator privileges",
        ].joined(separator: "\n")
        guard let script = NSAppleScript(source: source) else {
            showFailure(logPath: logURL.path)
            return
        }
        var errorInfo: NSDictionary?
        script.executeAndReturnError(&errorInfo)
        if let errorInfo = errorInfo {
            let code = (errorInfo["NSAppleScriptErrorNumber"] as? Int) ?? 0
            if code == -128 {
                // The user cancelled the administrator prompt: nothing was touched.
                showIntro()
            } else {
                showFailure(logPath: logURL.path)
            }
        } else {
            showDone()
        }
    }

    private func appleScriptLiteral(_ value: String) -> String {
        let escaped = value
            .replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "\"", with: "\\\"")
        return "\"" + escaped + "\""
    }

    // MARK: - State checks

    private static func isInstalled() -> Bool {
        installedPaths.contains { FileManager.default.fileExists(atPath: $0) }
    }

    private static func isRunning() -> Bool {
        !NSRunningApplication.runningApplications(withBundleIdentifier: bundleID).isEmpty
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    private var controller: UninstallerController?

    func applicationDidFinishLaunching(_ notification: Notification) {
        UninstallerStrings.warmUp()
        installMainMenu()
        let controller = UninstallerController()
        self.controller = controller
        controller.start()
        NSApp.activate(ignoringOtherApps: true)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true
    }

    private func installMainMenu() {
        let mainMenu = NSMenu()
        let appItem = NSMenuItem()
        mainMenu.addItem(appItem)
        let appMenu = NSMenu()
        appMenu.addItem(
            NSMenuItem(
                title: UninstallerStrings.quit,
                action: #selector(NSApplication.terminate(_:)),
                keyEquivalent: "q"
            )
        )
        appItem.submenu = appMenu
        NSApp.mainMenu = mainMenu
    }
}

let application = NSApplication.shared
let applicationDelegate = AppDelegate()
application.delegate = applicationDelegate
application.setActivationPolicy(.regular)
application.run()
