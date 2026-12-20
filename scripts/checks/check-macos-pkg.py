#!/usr/bin/env python3
"""Mechanical gate for the macOS pkg wizard and the Uninstall HiFiShifter.app.

The macOS download used to be one 'pkgbuild --root' component package. That is a real pkg, it
installs the right files, and Installer shows it as a single "Install" button -- which is
exactly the problem: no welcome page, no read-me, no licence, no choice of what to install, and
nothing that removes it afterwards. The Windows installer has had all four for a while, so the
gap was invisible in code review and only visible on a Mac.

The fix is a product archive ('productbuild --distribution') built from one component package
per choice, plus an Uninstall HiFiShifter.app. Every piece of that can be wrong in a way that
still builds:

  * the Distribution XML can reference a pkg-ref filename that package.sh never writes;
  * a choice can be enabled for the model library, which produces an install with no weights
    and an app that starts and cannot synthesise;
  * a .lproj folder can be named with the ISO tags the frontend uses (zh-CN), which Installer
    never looks for, leaving a five-language installer that shows English;
  * a page can be left at the resource root, where productbuild prefers it over every .lproj
    copy -- the English page then shadows all five translations;
  * the uninstaller can be an installer in disguise: Installer.app owns the Install button and
    the "Standard Install" page, and no Distribution XML field changes them;
  * the uninstaller can remove paths the app does not use, and keep the ones it does;
  * the artifact can be built and never uploaded.

Only a Mac can prove the round trip and the language Installer actually picks; that is the
workflow's "Assert macOS pkg layout and round trip" step. This gate proves the wiring and the
generated layout.

[Why the workflow also runs this file] `productbuild` re-serializes the Distribution it embeds:
attributes are reordered and `installKBytes` is added. A grep for 'id="app" title=...' therefore
proves nothing about the packaged artifact, and would break the day the order changes. The
workflow passes the extracted Distribution back to this file with --distribution, so the rules
above are applied to the real artifact by the same code that checks the generator.

  python3 scripts/checks/check-macos-pkg.py                          # the whole gate
  python3 scripts/checks/check-macos-pkg.py --distribution FILE --kind=install

Exit code 0 when every rule holds.
"""

from __future__ import annotations

import json
import pathlib
import plistlib
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ElementTree

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = pathlib.Path(__file__).resolve().parents[2]
GENERATOR = ROOT / "scripts/release/build-macos-pkg.mjs"
UNINSTALL_SH = ROOT / "scripts/release/macos-pkg/uninstall.sh"
PACKAGE_SH = ROOT / "scripts/build/unix/package.sh"
WORKFLOW = ROOT / ".github/workflows/build.yml"
TAURI_CONF = ROOT / "backend/src-tauri/tauri.conf.json"
APP_PATHS = ROOT / "backend/hifishifter-kernel/src/app_paths.rs"

# Installer looks for these folder names, not for the ISO tags the frontend uses. The two
# Chinese ones are the canonical identifiers (`zh-Hans`, `zh-Hant`), not the legacy
# `zh_CN`/`zh_TW` spelling: productbuild rewrites the legacy names to these on the way into
# the archive, so "zh_CN.lproj" in the generated layout is a name no packaged pkg carries.
# `en` is not special: English is a real localization (en.lproj) and the fallback for every
# language without a folder, while a page left at the resource root shadows all of them.
LOCALIZED = ("en", "ja", "ko", "zh-Hans", "zh-Hant")
PAGES = ("welcome.html", "readme.html", "conclusion.html")

# .lproj folder -> catalog locale. The wizard reads the same five-language catalog as the
# rest of the product; this is the only place the two naming schemes meet.
LPROJ_LOCALE = {
    "en": "en-US",
    "ja": "ja-JP",
    "ko": "ko-KR",
    "zh-Hans": "zh-CN",
    "zh-Hant": "zh-TW",
}

UNINSTALLER_APP = ROOT / "scripts/release/macos-pkg/uninstaller-app"
UNINSTALLER_MAIN = UNINSTALLER_APP / "main.swift"
UNINSTALLER_PLIST = UNINSTALLER_APP / "Info.plist.in"

# A product version is not a model size; a number followed by a storage unit is.
SIZE_CLAIM = re.compile(r"\b\d+(?:\.\d+)?\s*(?:MB|GB|MiB|GiB|TB)\b")


def read(path: pathlib.Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise SystemExit("check-macos-pkg: cannot read %s: %s" % (path, error))


def catalog_strings() -> dict[str, dict[str, str]]:
    """The installer copy from frontend/src/i18n, keyed by locale.

    [Why this calls the loader instead of parsing the .ts] The generators compile the catalog
    with esbuild (see scripts/release/catalog.mjs). Going through the same loader means this
    gate checks the values the installers actually receive, not a look-alike.
    """
    node = shutil.which("node")
    if node is None:
        raise SystemExit(
            "check-macos-pkg: node is not on PATH; the installer pages are generated from the "
            "i18n catalog and this gate cannot read them without it"
        )
    script = (
        "import { collectInstallerStrings } from './scripts/release/catalog.mjs';"
        "const { catalogs } = await collectInstallerStrings();"
        "console.log(JSON.stringify(Object.fromEntries(catalogs.map("
        "({ locale, catalog }) => [locale, catalog]))));"
    )
    result = subprocess.run(
        [node, "--input-type=module", "-e", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        raise SystemExit(
            "check-macos-pkg: cannot read the installer catalog:\n%s%s"
            % (result.stdout, result.stderr)
        )
    return json.loads(result.stdout)


_STRING_ENTRY = re.compile(r'^"((?:[^"\\]|\\.)*)" = "((?:[^"\\]|\\.)*)";$', re.M)


def strings_entries(text: str) -> dict[str, str]:
    """The quoted key -> quoted value pairs of a .strings file (escapes left as written)."""
    return {match.group(1): match.group(2) for match in _STRING_ENTRY.finditer(text)}


def strings_unescape(value: str) -> str:
    """Decode the escapes stringsFile() writes (newline, quote, backslash)."""
    out: list[str] = []
    index = 0
    while index < len(value):
        char = value[index]
        if char == "\\" and index + 1 < len(value):
            following = value[index + 1]
            if following == "n":
                out.append("\n")
            elif following == '"':
                out.append('"')
            elif following == "\\":
                out.append("\\")
            else:
                out.append(following)
            index += 2
        else:
            out.append(char)
            index += 1
    return "".join(out)


def step_block(workflow: str, step_name: str) -> str | None:
    """The YAML lines belonging to one step (up to the next '- name:' at the same level)."""
    lines = workflow.splitlines()
    for index, line in enumerate(lines):
        if line.strip() == "- name: " + step_name:
            indent = len(line) - len(line.lstrip())
            block = [line]
            for follow in lines[index + 1 :]:
                stripped = follow.strip()
                if stripped.startswith("- name:") and (len(follow) - len(follow.lstrip())) == indent:
                    break
                block.append(follow)
            return "\n".join(block)
    return None


def code_only(text: str) -> str:
    """The text with whole-line comments removed.

    [Why every needle check goes through this] A rule that a commented-out line can satisfy is
    not a rule: commenting out "export HFS_PLATFORM_ARCH=universal" once kept a gate green
    while the artifact was named after the host. The needles below are all things a build
    actually executes, so a comment mentioning them proves nothing.
    """
    return "\n".join(line for line in text.splitlines() if not line.strip().startswith("#"))


def run_generator(kind: str, out: pathlib.Path, formats: str | None = None) -> None:
    node = shutil.which("node")
    if node is None:
        raise SystemExit(
            "check-macos-pkg: node is not on PATH; the installer pages are generated from the "
            "i18n catalog and this gate cannot read them without it"
        )
    command = [node, str(GENERATOR), "--kind=" + kind, "--out=" + str(out), "--version=1.2.3"]
    if formats is not None:
        command.append("--formats=" + formats)
    result = subprocess.run(
        command, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    if result.returncode != 0:
        raise SystemExit(
            "check-macos-pkg: the layout generator failed for --kind=%s:\n%s%s"
            % (kind, result.stdout, result.stderr)
        )


def generated_files(out: pathlib.Path) -> list[pathlib.Path]:
    return sorted(path for path in out.rglob("*") if path.is_file())


def package_entries(root: ElementTree.Element) -> dict[str, list[tuple[str, str | None]]]:
    """id -> [(file text, version attribute)] for every top-level <pkg-ref>.

    [Why a list and not one string per id] productbuild writes **two** entries for each
    component package: one that names the file ("#app.pkg", carrying version and
    installKBytes) and a second that carries only <bundle-version>. Collapsing them into a
    single string keeps whichever came last -- the version-less one -- and the gate then
    reports "carries no version" and "installs ''" for a product archive that is correct.
    """
    entries: dict[str, list[tuple[str, str | None]]] = {}
    for ref in root.findall("pkg-ref"):
        entries.setdefault(ref.get("id") or "", []).append(
            ((ref.text or "").strip(), ref.get("version"))
        )
    return entries


def package_files(entries: list[tuple[str, str | None]]) -> list[str]:
    """The component package filenames the entries name, with productbuild's '#' removed."""
    names = []
    for text, _ in entries:
        name = text[1:] if text.startswith("#") else text
        if name:
            names.append(name)
    return names


def check_install(dist: pathlib.Path, bundle_id: str, findings: list[str]) -> None:
    try:
        root = ElementTree.parse(dist).getroot()
    except ElementTree.ParseError as error:
        findings.append("distribution.xml is not well-formed XML: %s" % error)
        return
    if root.tag != "installer-gui-script":
        findings.append("distribution.xml: root element is %r, not installer-gui-script" % root.tag)
        return
    if root.get("minSpecVersion") != "2":
        findings.append(
            "distribution.xml: minSpecVersion must be 2 -- <domains> and the boolean "
            "attributes are ignored by older readers"
        )

    # ── Choices ──
    outline = root.find("choices-outline")
    if outline is None:
        findings.append("distribution.xml: no <choices-outline>; Installer would show no choices")
        outline_ids: list[str] = []
    else:
        outline_ids = [line.get("choice") or "" for line in outline.findall("line")]

    choices = {choice.get("id"): choice for choice in root.findall("choice")}
    if outline_ids != ["app", "models", "hfs", "vst3", "clap"]:
        findings.append(
            "distribution.xml: the choices page must offer app, models, hfs, vst3, clap in that "
            "order (found %s)" % (outline_ids or "none")
        )
    if sorted(choices) != sorted(outline_ids):
        findings.append(
            "distribution.xml: <choices-outline> and <choice> disagree (%s vs %s)"
            % (sorted(outline_ids), sorted(choices))
        )

    for choice_id, choice in choices.items():
        title = (choice.get("title") or "").strip()
        description = (choice.get("description") or "").strip()
        if not title or not description:
            findings.append(
                "distribution.xml: choice %r has an empty title or description; Installer shows "
                "a blank row" % choice_id
            )
        if choice.get("start_selected") != "true":
            findings.append(
                "distribution.xml: choice %r does not start selected; a default install would "
                "skip it" % choice_id
            )
        if len(choice.findall("pkg-ref")) != 1:
            findings.append(
                "distribution.xml: choice %r must reference exactly one component package"
                % choice_id
            )

    # The app and the model library are the two pieces nothing can run without. Making either
    # selectable is the mistake that produces "the app opens and never synthesises".
    for choice_id in ("app", "models"):
        if choice_id in choices and choices[choice_id].get("enabled") != "false":
            findings.append(
                "distribution.xml: choice %r must not be deselectable -- there is no in-app "
                "model download and no fallback payload" % choice_id
            )
    for choice_id in ("hfs", "vst3", "clap"):
        if choice_id in choices and choices[choice_id].get("enabled") != "true":
            findings.append(
                "distribution.xml: choice %r must be selectable -- it is the whole point of the "
                "choices page" % choice_id
            )

    # ── Package references ──
    refs = package_entries(root)
    for choice_id, choice in choices.items():
        referenced = choice.find("pkg-ref")
        if referenced is None:
            continue
        target = referenced.get("id")
        if target not in refs:
            findings.append(
                "distribution.xml: choice %r points at pkg-ref %r, which is never defined"
                % (choice_id, target)
            )
            continue
        named = package_files(refs[target])
        if choice_id + ".pkg" not in named:
            findings.append(
                "distribution.xml: choice %r installs %r; package.sh writes %r"
                % (choice_id, named or "nothing", choice_id + ".pkg")
            )
    for target, entries in refs.items():
        if not any(version for _, version in entries):
            findings.append(
                "distribution.xml: pkg-ref %r carries no version; productbuild rejects a "
                "reference that does not match the component package" % target
            )

    # ── Wizard pages ──
    for tag, filename in (
        ("welcome", "welcome.html"),
        ("readme", "readme.html"),
        ("license", "license.txt"),
        ("conclusion", "conclusion.html"),
    ):
        element = root.find(tag)
        if element is None:
            findings.append(
                "distribution.xml: no <%s> page -- the wizard degrades to a bare Install button"
                % tag
            )
            continue
        if element.get("file") != filename:
            findings.append(
                "distribution.xml: <%s file=%r> should name %r"
                % (tag, element.get("file"), filename)
            )

    # ── Host requirements ──
    volume_check = root.find("volume-check")
    if volume_check is None or volume_check.find("allowed-os-versions/os-version") is None:
        findings.append(
            "distribution.xml: no <volume-check>/<allowed-os-versions>; the package would "
            "install on a macOS the binaries were never built for"
        )
    must_close = root.find("must-close")
    if must_close is None:
        findings.append(
            "distribution.xml: no <must-close>; overwriting a running app fails halfway through "
            "the install instead of offering to quit it"
        )
    else:
        apps = [app.get("id") for app in must_close.findall("app")]
        if apps != [bundle_id]:
            findings.append(
                "distribution.xml: <must-close> names %s, but the app's bundle identifier is %r"
                % (apps or "nothing", bundle_id)
            )

    domains = root.find("domains")
    if domains is None or domains.get("enable_anywhere") != "false":
        findings.append(
            'distribution.xml: <domains enable_anywhere="false"> is missing; the payload uses '
            "absolute paths, so a second volume would receive a half-working copy"
        )
    options = root.find("options")
    if options is None or options.get("customize") != "always":
        findings.append(
            'distribution.xml: <options customize="always"> is missing; Installer hides the '
            "choices page behind a Customize button the user may never press"
        )


def check_uninstaller_app(
    app_strings: pathlib.Path,
    catalog: dict[str, dict[str, str]],
    findings: list[str],
) -> None:
    """The uninstaller is an app, not a pkg: Installer's Install button cannot be changed."""
    if not UNINSTALLER_MAIN.is_file():
        findings.append(
            "scripts/release/macos-pkg/uninstaller-app/main.swift is missing; there is no "
            "uninstaller"
        )
        return
    if not UNINSTALLER_PLIST.is_file():
        findings.append("scripts/release/macos-pkg/uninstaller-app/Info.plist.in is missing")
        return

    main = read(UNINSTALLER_MAIN)
    for needle, why in (
        ("NSAppleScript", "the app never runs uninstall.sh with the administrator prompt"),
        (
            "with administrator privileges",
            "the removal would not ask for the administrator rights it needs",
        ),
        ('forResource: "uninstall"', "the app does not run the bundled uninstall.sh"),
        ("NSRunningApplication", "the app does not check whether HiFiShifter is still running"),
        ("com.arounder.hifishifter", "the app does not check the HiFiShifter bundle identifier"),
        ("NSLocalizedString(", "the app shows copy that is not in the five-language tables"),
    ):
        if needle not in main:
            findings.append("uninstaller-app/main.swift: %s (%r missing)" % (why, needle))

    keys = set(re.findall(r'NSLocalizedString\(\s*"([a-z0-9_]+)"', main))
    if len(keys) < 8:
        findings.append(
            "uninstaller-app/main.swift: only %d NSLocalizedString keys; the app's UI cannot be "
            "localized" % len(keys)
        )
    required = {
        "installer_macos_uninstaller_app_uninstall",
        "installer_macos_uninstaller_app_cancel",
        "installer_macos_uninstaller_app_quit",
        "installer_macos_uninstaller_app_progress",
        "installer_macos_uninstaller_app_failed_title",
        "installer_macos_uninstaller_app_failed_body",
        "installer_macos_uninstaller_app_not_installed",
        "installer_macos_uninstaller_app_running",
    }
    missing_required = sorted(required - keys)
    if missing_required:
        findings.append(
            "uninstaller-app/main.swift: the app is missing the keys %s" % missing_required
        )

    plist_text = read(UNINSTALLER_PLIST)
    if plist_text.count("@VERSION@") != 2:
        findings.append(
            "uninstaller-app/Info.plist.in: CFBundleShortVersionString and CFBundleVersion must "
            "both be @VERSION@ (package.sh substitutes the numeric version)"
        )
    try:
        plist = plistlib.loads(plist_text.replace("@VERSION@", "0.0.0").encode("utf-8"))
    except Exception as error:  # plistlib raises several exception types for malformed input
        findings.append("uninstaller-app/Info.plist.in is not a valid property list: %s" % error)
        plist = {}
    for key, expected, why in (
        ("CFBundleIdentifier", "com.arounder.hifishifter.uninstaller", "its identity"),
        ("CFBundleExecutable", "Uninstall HiFiShifter", "the executable name in Contents/MacOS"),
        ("CFBundlePackageType", "APPL", "an application bundle"),
        ("CFBundleDevelopmentRegion", "en", "the fallback localization"),
        ("LSMinimumSystemVersion", "11.0", "the minimum macOS the binaries are built for"),
    ):
        if plist.get(key) != expected:
            findings.append(
                "uninstaller-app/Info.plist.in: %s must be %r (%s)" % (key, expected, why)
            )
    localizations = plist.get("CFBundleLocalizations")
    if not isinstance(localizations, list) or sorted(localizations) != sorted(LOCALIZED):
        findings.append(
            "uninstaller-app/Info.plist.in: CFBundleLocalizations must name all five languages "
            "(found %s)" % (localizations or "none")
        )

    for language in LOCALIZED:
        path = app_strings / (language + ".lproj") / "Localizable.strings"
        if not path.is_file():
            findings.append(
                "the uninstaller app has no %s.lproj/Localizable.strings; its window would show "
                "keys instead of words" % language
            )
            continue
        entries = strings_entries(read(path))
        missing = sorted(key for key in keys if key not in entries)
        if missing:
            findings.append(
                "%s.lproj/Localizable.strings of the uninstaller app misses %s"
                % (language, missing)
            )
            continue
        locale = LPROJ_LOCALE[language]
        for key in sorted(keys):
            expected = catalog[locale].get(key)
            if expected is None:
                findings.append("%s catalog has no %s key" % (locale, key))
                break
            if strings_unescape(entries[key]) != expected:
                findings.append(
                    "%s.lproj/Localizable.strings: %s does not match the %s catalog"
                    % (language, key, locale)
                )
                break


def check_one_distribution(argv: list[str]) -> int:
    """Validate one Distribution XML, as extracted from a built product archive."""
    path = None
    kind = "install"
    index = 0
    while index < len(argv):
        argument = argv[index]
        if argument == "--distribution":
            index += 1
            if index >= len(argv):
                raise SystemExit("check-macos-pkg: --distribution requires a path")
            path = pathlib.Path(argv[index])
        elif argument.startswith("--distribution="):
            path = pathlib.Path(argument.split("=", 1)[1])
        elif argument.startswith("--kind="):
            kind = argument.split("=", 1)[1]
        else:
            raise SystemExit("check-macos-pkg: unknown argument %r" % argument)
        index += 1
    if path is None:
        raise SystemExit("check-macos-pkg: --distribution requires a path")
    if kind != "install":
        raise SystemExit(
            "check-macos-pkg: --kind must be install; the uninstaller is an app, not a "
            "distribution"
        )
    if not path.is_file():
        raise SystemExit("check-macos-pkg: no such file: %s" % path)

    try:
        identifier = json.loads(read(TAURI_CONF))["identifier"]
    except (json.JSONDecodeError, KeyError) as error:
        raise SystemExit(
            "check-macos-pkg: cannot read the identifier from tauri.conf.json: %s" % error
        )

    findings: list[str] = []
    check_install(path, identifier, findings)
    if findings:
        for finding in findings:
            print("check-macos-pkg: %s" % finding, file=sys.stderr)
        return 1
    print("check-macos-pkg: the packaged Distribution still says what it said before packaging")
    return 0


def main() -> int:
    argv = sys.argv[1:]
    if "--distribution" in argv:
        return check_one_distribution(argv)

    findings: list[str] = []
    package_raw = read(PACKAGE_SH)
    package_code = code_only(package_raw)
    workflow = read(WORKFLOW)
    uninstall_raw = read(UNINSTALL_SH)
    uninstall = code_only(uninstall_raw)
    app_paths = read(APP_PATHS)

    try:
        identifier = json.loads(read(TAURI_CONF))["identifier"]
    except (json.JSONDecodeError, KeyError) as error:
        raise SystemExit(
            "check-macos-pkg: cannot read the identifier from tauri.conf.json: %s" % error
        )

    # ── 1. The generated layout ──
    with tempfile.TemporaryDirectory(prefix="hfs-macpkg-") as temp:
        install = pathlib.Path(temp) / "install"
        app_strings = pathlib.Path(temp) / "uninstaller-app-strings"
        run_generator("install", install)
        run_generator("uninstaller-app", app_strings)
        run_generator("install", pathlib.Path(temp) / "vst3only", formats="vst3")

        check_install(install / "distribution.xml", identifier, findings)
        catalog = catalog_strings()
        check_uninstaller_app(app_strings, catalog, findings)

        # --formats has to reach the choices page: a build without CLAP must not offer it.
        vst3_only = ElementTree.parse(
            pathlib.Path(temp) / "vst3only" / "distribution.xml"
        ).getroot()
        offered = [line.get("choice") for line in vst3_only.findall("choices-outline/line")]
        if offered != ["app", "models", "hfs", "vst3"]:
            findings.append(
                "distribution.xml: --formats=vst3 must offer app, models, hfs, vst3 only (found %s); "
                "a choice with no component package makes productbuild fail" % offered
            )

        # [Why the root must not hold pages] productbuild prefers a bare page in the resource
        # root over the same page in every .lproj folder (rime/squirrel #1152). An English page
        # left there is not a fallback -- it is the only page anyone sees.
        expected_root = sorted(
            ["distribution.xml", "license.txt"] + [lang + ".lproj" for lang in LOCALIZED]
        )
        actual_root = sorted(entry.name for entry in install.iterdir())
        if actual_root != expected_root:
            findings.append(
                "the installer layout root must hold only distribution.xml, license.txt and the "
                "five .lproj folders (found %s); a page at the root shadows every translation"
                % actual_root
            )
        for name in PAGES + ("Localizable.strings",):
            if (install / name).exists():
                findings.append(
                    "the installer layout has a %s at the resource root; productbuild prefers it "
                    "over the .lproj copies and the wizard would show one language for everyone"
                    % name
                )

        distribution_root = ElementTree.parse(install / "distribution.xml").getroot()
        choice_titles = [choice.get("title") for choice in distribution_root.findall("choice")]

        for language in LOCALIZED:
            for page in PAGES:
                if not (install / (language + ".lproj") / page).is_file():
                    findings.append(
                        "the installer layout has no %s.lproj/%s; Installer would show English"
                        % (language, page)
                    )
            strings = install / (language + ".lproj") / "Localizable.strings"
            if not strings.is_file():
                findings.append(
                    "the installer layout has no %s.lproj/Localizable.strings; the choice titles "
                    "would stay English" % language
                )
                continue
            entries = strings_entries(read(strings))
            if len(entries) < 2 * len(choice_titles):
                findings.append(
                    "%s.lproj/Localizable.strings has %d entries for %d choices"
                    % (language, len(entries), len(choice_titles))
                )
            for title in choice_titles:
                if title not in entries:
                    findings.append(
                        "%s.lproj/Localizable.strings has no entry for choice title %r"
                        % (language, title)
                    )

        # [Why the English page is the reference now] English is en.lproj like any other
        # language; a .lproj holding a copy of it is not a translation.
        english = install / "en.lproj" / "welcome.html"
        if english.is_file():
            english_text = english.read_text(encoding="utf-8")
            for language in LOCALIZED:
                if language == "en":
                    continue
                page = install / (language + ".lproj") / "welcome.html"
                if page.is_file() and page.read_text(encoding="utf-8") == english_text:
                    findings.append(
                        "%s.lproj/welcome.html is byte-identical to the English page; the copy was "
                        "never translated" % language
                    )

        # Every .lproj must carry the catalog's own words, not a look-alike: the welcome title
        # and the app choice title are enough to prove which locale's strings ended up there.
        english_app_title = catalog["en-US"]["installer_component_app"]
        for language in LOCALIZED:
            locale = LPROJ_LOCALE[language]
            welcome = install / (language + ".lproj") / "welcome.html"
            if welcome.is_file() and (
                catalog[locale]["installer_macos_welcome_title"]
                not in welcome.read_text(encoding="utf-8")
            ):
                findings.append(
                    "%s.lproj/welcome.html does not contain the %s welcome title from the catalog"
                    % (language, locale)
                )
            strings = install / (language + ".lproj") / "Localizable.strings"
            if strings.is_file():
                entries = strings_entries(read(strings))
                actual = strings_unescape(entries.get(english_app_title, ""))
                expected = catalog[locale]["installer_component_app"]
                if actual != expected:
                    findings.append(
                        "%s.lproj/Localizable.strings maps the app choice title to %r, expected "
                        "%r from the %s catalog" % (language, actual, expected, locale)
                    )

        # The licence page must be the repository's LICENSE, byte for byte: a translated or
        # reformatted licence is a different legal document.
        license_copy = install / "license.txt"
        if not license_copy.is_file():
            findings.append("the installer layout has no license.txt")
        elif license_copy.read_bytes() != (ROOT / "LICENSE").read_bytes():
            findings.append("license.txt is not a byte copy of LICENSE")

        # No concrete model sizes anywhere in the generated copy: the numbers live in
        # models.json and nowhere else.
        for path in generated_files(install) + generated_files(app_strings):
            match = SIZE_CLAIM.search(path.read_text(encoding="utf-8", errors="replace"))
            if match:
                findings.append(
                    "generated %s restates a model size (%r); the manifest owns those numbers"
                    % (path.name, match.group(0))
                )

    # ── 2. package.sh must build what the distribution references ──
    if package_code.count("productbuild --distribution") != 1:
        findings.append(
            "scripts/build/unix/package.sh: expected exactly one productbuild --distribution "
            "call (the installer; the uninstaller is an app, not a package), found %d"
            % package_code.count("productbuild --distribution")
        )
    for needle, why in (
        ("--kind=install", "the installer layout is never generated"),
        (
            "--kind=uninstaller-app",
            "the uninstaller app's Localizable.strings are never generated",
        ),
        ("--package-path", "productbuild is not told where the component packages are"),
        ("--resources", "productbuild is not told where the localized pages are"),
        ("ensure_macos_pkg_node_deps", "the layout generator's esbuild dependency is never ensured"),
        (
            "npm ci",
            "the esbuild dependency is never ensured; --reuse-frontend installs nothing, so a "
            "fresh checkout cannot generate the layout",
        ),
        ("com.arounder.hifishifter.$choice", "component identifiers are not derived from the choice"),
        ("macos_component_pkg app", "the app component package is never built"),
        ("macos_component_pkg models", "the model-library component package is never built"),
        ("macos_component_pkg hfs", "the headless-CLI component package is never built"),
        # A relocatable bundle is the bug this gate exists to prevent: Installer finds the
        # bundle elsewhere on disk, upgrades that copy, writes the receipt, and leaves
        # /Applications empty -- which looks exactly like a working install until it is run.
        (
            "BundleIsRelocatable",
            "component bundles stay relocatable; Installer would install over a copy it finds "
            "elsewhere on disk instead of the payload path",
        ),
        ("--component-plist", "the component plist that pins the bundles is never passed"),
        (
            '"Applications/HiFiShifter.app"',
            "the app component is not pinned to /Applications",
        ),
        (
            '"Applications/Uninstall HiFiShifter.app"',
            "the uninstaller app is not pinned to /Applications in the app component",
        ),
        ("package_macos_uninstaller_app", "the uninstaller app is never packaged"),
        ("swiftc", "the uninstaller app is never compiled"),
        ("lipo", "the uninstaller app is not built universal"),
        ("ditto -c -k --keepParent", "the uninstaller app is never zipped"),
        ("uninstaller.zip", "the uninstaller artifact is never named"),
    ):
        if needle not in package_code:
            findings.append("scripts/build/unix/package.sh: %s (%r missing)" % (why, needle))
    for retired, why in (
        ("--nopayload", "the retired uninstaller pkg is still built"),
        ("--scripts", "the retired uninstaller pkg is still built"),
        ("Uninstall HiFiShifter.pkg", "the retired uninstaller pkg is still copied into the payload"),
        ("package_macos_uninstaller()", "the retired uninstaller pkg builder is still defined"),
    ):
        if retired in package_code:
            findings.append("scripts/build/unix/package.sh: %s (%r still present)" % (why, retired))
    if re.search(r"--kind=uninstall(?!er-app)", package_code):
        findings.append(
            "scripts/build/unix/package.sh: the retired uninstaller pkg layout is still generated"
        )
    for choice in ("hfs", "vst3", "clap"):
        if "macos_component_pkg " + choice not in package_code:
            findings.append(
                "scripts/build/unix/package.sh: the %r component package is never built" % choice
            )
    # The order that matters is the one in the entry point, not the order of the definitions:
    # the unified package embeds a copy of the uninstaller app, so it has to exist first.
    entry_point = package_raw.find("# ── Entry point")
    if entry_point < 0:
        findings.append("scripts/build/unix/package.sh: the entry point marker is gone")
    else:
        calls = code_only(package_raw[entry_point:])
        uninstaller_call = calls.find("package_macos_uninstaller_app")
        unified_call = calls.find("package_macos_unified")
        if uninstaller_call < 0 or unified_call < 0:
            findings.append(
                "scripts/build/unix/package.sh: the entry point no longer packages both the "
                "uninstaller app and the unified package"
            )
        elif uninstaller_call > unified_call:
            findings.append(
                "scripts/build/unix/package.sh: the uninstaller app must be packaged before the "
                "unified package, which embeds a copy of it"
            )

    # ── 3. The uninstaller must remove what the app actually writes ──
    product_dir_match = re.search(r'PRODUCT_DIR: &str = "([^"]+)"', app_paths)
    if product_dir_match is None:
        findings.append(
            "backend/hifishifter-kernel/src/app_paths.rs: PRODUCT_DIR is no longer a plain string "
            "literal, so this gate cannot derive the directory names"
        )
    else:
        product_dir = product_dir_match.group(1)
        # Derived data goes, user data stays. That distinction is what makes the uninstaller
        # safe to run: "models-user" holds weights the installer never wrote, and the plug-in
        # notepad is text somebody typed.
        for relative in (
            "Library/Caches/" + product_dir,
            "Library/Logs/" + product_dir,
        ):
            if relative not in uninstall:
                findings.append(
                    "scripts/release/macos-pkg/uninstall.sh: %r is never removed, but it is "
                    "derived data the app writes (see app_paths.rs)" % relative
                )
        support = "Library/Application Support/" + product_dir
        for line in uninstall.splitlines():
            if line.strip().startswith("remove ") and 'remove "$home/' + support in line:
                findings.append(
                    "scripts/release/macos-pkg/uninstall.sh: %r is deleted, but that directory "
                    "holds the user's settings, plug-in notes and their own model files "
                    "(models-user); an uninstaller must not remove data the installer never "
                    "wrote" % support
                )
        if not any("kept" in line and support in line for line in uninstall.splitlines()):
            findings.append(
                "scripts/release/macos-pkg/uninstall.sh: nothing records that %r is kept, so "
                "the user cannot find their settings or their own models afterwards" % support
            )
    for path in (
        "/Applications/HiFiShifter.app",
        "/Applications/Uninstall HiFiShifter.app",
        "/usr/local/bin/hifishifter-hfs",
        "/Library/Audio/Plug-Ins/VST3/HiFiShifter.vst3",
        "/Library/Audio/Plug-Ins/CLAP/HiFiShifter.clap",
    ):
        if path not in uninstall:
            findings.append("scripts/release/macos-pkg/uninstall.sh: %r is never removed" % path)
    app_removal = uninstall.find('remove "/Applications/Uninstall HiFiShifter.app"')
    payload_removal = uninstall.find('remove "/Library/Application Support/HiFiShifter"')
    if app_removal < 0:
        findings.append(
            "scripts/release/macos-pkg/uninstall.sh: the uninstaller app never removes itself"
        )
    elif payload_removal >= 0 and app_removal < payload_removal:
        findings.append(
            "scripts/release/macos-pkg/uninstall.sh: the uninstaller app must remove itself last; "
            "the script lives inside the bundle it is deleting"
        )
    if "pkgutil --forget" not in uninstall:
        findings.append(
            "scripts/release/macos-pkg/uninstall.sh: the receipts are never forgotten, so the "
            "next installer treats the machine as an upgrade"
        )
    if not uninstall_raw.lstrip().startswith("#!/bin/bash"):
        findings.append("scripts/release/macos-pkg/uninstall.sh: no #!/bin/bash shebang")
    if "\nset -e" in uninstall or "\nset -eu" in uninstall or "\nset -euo" in uninstall:
        findings.append(
            "scripts/release/macos-pkg/uninstall.sh: set -e must not be used -- a path that does "
            "not exist is the normal case, and aborting halfway leaves a machine that is neither "
            "installed nor clean"
        )
    if "failures=$((failures + 1))" not in uninstall or "failures=0" not in uninstall:
        findings.append(
            "scripts/release/macos-pkg/uninstall.sh: remove() must count failed removals; the app "
            "shows its failure page only when the script exits non-zero"
        )
    if "exit 1" not in uninstall:
        findings.append(
            "scripts/release/macos-pkg/uninstall.sh: a removal that fails must exit 1 so the app "
            "does not report success"
        )
    if not uninstall_raw.rstrip().endswith("exit 0"):
        findings.append(
            "scripts/release/macos-pkg/uninstall.sh: the success path must end with exit 0"
        )

    # ── 4. The workflow must prove the round trip and ship both artifacts ──
    assert_step = step_block(workflow, "Assert macOS pkg layout and round trip")
    if assert_step is None:
        findings.append(
            "build.yml: step 'Assert macOS pkg layout and round trip' is missing -- nothing "
            "would install the package before a user does"
        )
    else:
        assert_code = code_only(assert_step)
        if "continue-on-error" in assert_code:
            findings.append(
                "build.yml: 'Assert macOS pkg layout and round trip' must not be "
                "continue-on-error; an assertion that cannot fail is documentation"
            )
        for needle, why in (
            ("pkgutil --expand-full", "the archive's Distribution and resources are never read"),
            (".lproj", "the localized pages are never checked"),
            ("-uninstaller.zip", "the uninstaller app download is never exercised"),
            ("ditto -x -k", "the uninstaller app zip is never extracted"),
            ("installer -allowUntrusted", "nothing actually installs the package"),
            ("codesign --verify", "the installed app's signature is never verified"),
            ("pkgutil --pkgs", "the receipts are never checked"),
            (
                "check-macos-pkg.py --distribution",
                "the packaged Distribution is not checked by the same rules as the generator",
            ),
            ("-AppleLanguages", "the language Installer actually picks is never exercised"),
            ("showChoicesXML", "the localized choice titles are never read back"),
            ("lipo -archs", "the uninstaller app's slices are never checked"),
            ("Uninstall HiFiShifter.app", "the uninstaller app is never installed or exercised"),
            ("uninstall.sh", "the uninstaller app's removal script is never run"),
            (
                "for lang in en ja ko zh-Hans zh-Hant",
                "the five-language page loop skips English",
            ),
        ):
            if needle not in assert_code:
                findings.append(
                    "build.yml: 'Assert macOS pkg layout and round trip': %s (%r missing)"
                    % (why, needle)
                )
        for retired in ("-uninstaller.pkg", "kind=uninstall", "UDIST"):
            if retired in assert_code:
                findings.append(
                    "build.yml: 'Assert macOS pkg layout and round trip' still refers to the "
                    "retired uninstaller pkg (%r)" % retired
                )

    # [Why the macOS step and not "the Unix one"] Linux now uploads a directory of packages from
    # its own step, so a shared "Unix" step no longer exists; this rule is about the pkg only.
    upload = code_only(step_block(workflow, "Upload unified package (macOS)") or "")
    if "-uninstaller" not in upload or "matrix.name" not in upload:
        findings.append(
            "build.yml: the macOS upload glob ignores *-uninstaller.*; the artifact would be "
            "built and thrown away"
        )

    # ── 5. The retired uninstaller pkg must not survive in user-facing copy ──
    doc_files = [ROOT / "README.md"]
    doc_files += sorted((ROOT / "docs/i18n").glob("README_*.md"))
    doc_files += sorted((ROOT / "docs/i18n").glob("USERMANUAL*.md"))
    doc_files += sorted((ROOT / "frontend/src/i18n").glob("*.ts"))
    for doc in doc_files:
        text = read(doc)
        for needle in ("Uninstall HiFiShifter.pkg", "-uninstaller.pkg"):
            if needle in text:
                findings.append(
                    "%s still points at %r; the uninstaller is Uninstall HiFiShifter.app (and the "
                    "-uninstaller.zip download)" % (doc.relative_to(ROOT), needle)
                )

    if findings:
        for finding in findings:
            print("check-macos-pkg: %s" % finding, file=sys.stderr)
        return 1
    print(
        "check-macos-pkg: the product archive offers real choices, is localized in five "
        "languages, and Uninstall HiFiShifter.app removes what the installer wrote"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
