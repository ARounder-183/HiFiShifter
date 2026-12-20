//! Five-locale CLI copy for `hfs` — the same closed locale set as the app
//! (zh-CN, zh-TW, en-US, ja-JP, ko-KR).
//!
//! All user-facing CLI copy is keyed by stable message keys such as
//! `cli.cmd.describe.about`. The zh-CN source strings live in `locales/zh-CN.json`;
//! the other four locales live in `locales/<locale>.json`. A missing key falls
//! back to the zh-CN source, and the gate/tests fail when a catalog is incomplete.
//!
//! Machine identifiers (tool names, field names, enum values, error codes,
//! JSON keys, CLI flags) are never translated — the same rule as the app UI.

use clap::ValueEnum;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::OnceLock;

/// The five product locales. Order matches `frontend/src/i18n`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Locale {
    #[value(name = "zh-CN")]
    ZhCn,
    #[value(name = "zh-TW")]
    ZhTw,
    #[value(name = "en-US")]
    EnUs,
    #[value(name = "ja-JP")]
    JaJp,
    #[value(name = "ko-KR")]
    KoKr,
}

impl Locale {
    pub const ALL: [Locale; 5] = [
        Locale::ZhCn,
        Locale::ZhTw,
        Locale::EnUs,
        Locale::JaJp,
        Locale::KoKr,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Locale::ZhCn => "zh-CN",
            Locale::ZhTw => "zh-TW",
            Locale::EnUs => "en-US",
            Locale::JaJp => "ja-JP",
            Locale::KoKr => "ko-KR",
        }
    }

    /// Accept the app's locale names (zh-CN / zh_TW / zh-Hant / ja / ko / en ...).
    pub fn parse(text: &str) -> Option<Self> {
        let lowered = text.trim().to_ascii_lowercase().replace('_', "-");
        if lowered.is_empty() {
            return None;
        }
        if lowered == "zh-tw"
            || lowered == "zh-hk"
            || lowered == "zh-mo"
            || lowered.starts_with("zh-hant")
            || lowered == "zhtw"
        {
            return Some(Locale::ZhTw);
        }
        if lowered.starts_with("zh") {
            return Some(Locale::ZhCn);
        }
        if lowered.starts_with("ja") {
            return Some(Locale::JaJp);
        }
        if lowered.starts_with("ko") {
            return Some(Locale::KoKr);
        }
        if lowered.starts_with("en") {
            return Some(Locale::EnUs);
        }
        None
    }
}

static ACTIVE_LOCALE: AtomicU8 = AtomicU8::new(0);

pub fn set_active_locale(locale: Locale) {
    ACTIVE_LOCALE.store(locale_to_u8(locale), Ordering::Relaxed);
}

pub fn active_locale() -> Locale {
    u8_to_locale(ACTIVE_LOCALE.load(Ordering::Relaxed)).unwrap_or(Locale::ZhCn)
}

fn locale_to_u8(locale: Locale) -> u8 {
    match locale {
        Locale::ZhCn => 0,
        Locale::ZhTw => 1,
        Locale::EnUs => 2,
        Locale::JaJp => 3,
        Locale::KoKr => 4,
    }
}

fn u8_to_locale(value: u8) -> Option<Locale> {
    match value {
        0 => Some(Locale::ZhCn),
        1 => Some(Locale::ZhTw),
        2 => Some(Locale::EnUs),
        3 => Some(Locale::JaJp),
        4 => Some(Locale::KoKr),
        _ => None,
    }
}

fn catalog(locale: Locale) -> &'static HashMap<String, String> {
    static ZH_CN: OnceLock<HashMap<String, String>> = OnceLock::new();
    static ZH_TW: OnceLock<HashMap<String, String>> = OnceLock::new();
    static EN_US: OnceLock<HashMap<String, String>> = OnceLock::new();
    static JA_JP: OnceLock<HashMap<String, String>> = OnceLock::new();
    static KO_KR: OnceLock<HashMap<String, String>> = OnceLock::new();
    match locale {
        Locale::ZhCn => ZH_CN.get_or_init(|| load_catalog(include_str!("../locales/zh-CN.json"))),
        Locale::ZhTw => ZH_TW.get_or_init(|| load_catalog(include_str!("../locales/zh-TW.json"))),
        Locale::EnUs => EN_US.get_or_init(|| load_catalog(include_str!("../locales/en-US.json"))),
        Locale::JaJp => JA_JP.get_or_init(|| load_catalog(include_str!("../locales/ja-JP.json"))),
        Locale::KoKr => KO_KR.get_or_init(|| load_catalog(include_str!("../locales/ko-KR.json"))),
    }
}

fn load_catalog(text: &str) -> HashMap<String, String> {
    serde_json::from_str(text).unwrap_or_default()
}

/// All stable message keys in the zh-CN source catalog (sorted).
pub fn catalog_keys(locale: Locale) -> &'static [&'static str] {
    static KEYS: [OnceLock<Vec<&'static str>>; 5] = [
        OnceLock::new(), OnceLock::new(), OnceLock::new(), OnceLock::new(), OnceLock::new(),
    ];
    let index = locale_to_u8(locale) as usize;
    KEYS[index].get_or_init(|| {
        let mut keys: Vec<&'static str> = catalog(locale).keys().map(String::as_str).collect();
        keys.sort_unstable();
        keys
    })
}

/// Look up a stable message key. A missing key falls back to zh-CN, then to the key itself.
pub fn t(locale: Locale, key: &str) -> String {
    catalog(locale)
        .get(key)
        .or_else(|| catalog(Locale::ZhCn).get(key))
        .cloned()
        .unwrap_or_else(|| key.to_owned())
}

/// Compile-time keyed lookup for source files: `t!("cli.arg.workspace")`.
#[macro_export]
macro_rules! t {
    ($key:literal) => { $crate::cli_i18n::t($crate::cli_i18n::Locale::ZhCn, $key) };
}

pub fn has_translation(locale: Locale, key: &str) -> bool {
    catalog(locale).contains_key(key)
}

/// Translate a message key and replace `{name}` placeholders.
pub fn translate_template(locale: Locale, key: &str, vars: &[(&str, &str)]) -> String {
    let mut text = t(locale, key);
    for (name, value) in vars {
        text = text.replace(&format!("{{{name}}}"), value);
    }
    text
}

/// Locale from the raw argv before clap parses anything (`--lang VALUE` or
/// `--lang=VALUE`). Used to pick the language of `--help` itself.
pub fn locale_from_args(args: &[std::ffi::OsString]) -> Option<Locale> {
    let mut index = 1;
    let mut found = None;
    while index < args.len() {
        let Some(text) = args[index].to_str() else {
            index += 1;
            continue;
        };
        if text == "--" {
            break;
        }
        if let Some(value) = text.strip_prefix("--lang=") {
            found = Locale::parse(value);
        } else if text == "--lang" {
            if let Some(value) = args.get(index + 1).and_then(|v| v.to_str()) {
                found = Locale::parse(value);
                index += 1;
            }
        }
        index += 1;
    }
    found
}

/// Priority: explicit `--lang` > `HIFISHIFTER_LANG` > the app's saved locale >
/// the OS locale > en-US.
pub fn resolve_locale(explicit: Option<Locale>) -> Locale {
    if let Some(locale) = explicit {
        return locale;
    }
    if let Some(locale) = std::env::var_os("HIFISHIFTER_LANG")
        .and_then(|value| Locale::parse(&value.to_string_lossy()))
    {
        return locale;
    }
    if let Some(locale) = saved_app_locale() {
        return locale;
    }
    if let Some(locale) = system_locale() {
        return locale;
    }
    Locale::EnUs
}

fn saved_app_locale() -> Option<Locale> {
    let dir = hifishifter_kernel::app_paths::config_dir()?;
    let prefs = hifishifter_kernel::config::load_frontend_prefs(&dir);
    prefs.get("hifishifter.locale").and_then(|value| Locale::parse(value))
}

pub fn system_locale() -> Option<Locale> {
    for key in ["LC_ALL", "LC_MESSAGES", "LANG"] {
        if let Some(locale) = std::env::var_os(key)
            .and_then(|value| Locale::parse(&value.to_string_lossy()))
        {
            return Some(locale);
        }
    }
    #[cfg(windows)]
    if let Some(locale) = windows_locale() {
        return Some(locale);
    }
    None
}

#[cfg(windows)]
fn windows_locale() -> Option<Locale> {
    use windows_sys::Win32::Globalization::GetUserDefaultLocaleName;
    let mut buffer = [0u16; 85];
    let length = unsafe { GetUserDefaultLocaleName(buffer.as_mut_ptr(), buffer.len() as i32) };
    if length <= 1 {
        return None;
    }
    let name = String::from_utf16_lossy(&buffer[..(length as usize - 1)]);
    Locale::parse(&name)
}

/// Values embedded in the clap tree are the zh-CN source text from `t!(zh-CN, key)`.
/// A reverse index maps them back to their stable key for locale replacement.
fn translate_value(locale: Locale, value: &str) -> String {
    if locale == Locale::ZhCn { return value.to_owned(); }
    static REVERSE: OnceLock<HashMap<String, String>> = OnceLock::new();
    let reverse = REVERSE.get_or_init(|| {
        let source = catalog(Locale::ZhCn);
        source.iter().map(|(key, text)| (text.clone(), key.clone())).collect()
    });
    reverse.get(value).map(|key| t(locale, key)).unwrap_or_else(|| value.to_owned())
}

/// Apply the catalog to a clap command tree (about / long_about / after_help /
/// every argument's help). zh-CN is the source language and passes through.
pub fn localize_command(command: clap::Command, locale: Locale) -> clap::Command {
    if locale == Locale::ZhCn {
        return command;
    }
    localize_one(command, locale)
}

fn localize_one(mut command: clap::Command, locale: Locale) -> clap::Command {
    if let Some(about) = command.get_about().map(|value| value.to_string()) {
        command = command.about(translate_value(locale, &about));
    }
    if let Some(about) = command.get_long_about().map(|value| value.to_string()) {
        command = command.long_about(translate_value(locale, &about));
    }
    if let Some(help) = command.get_after_help().map(|value| value.to_string()) {
        command = command.after_help(localize_after_help(locale, &help));
    }
    command = command.mut_args(|arg| {
        let mut arg = arg;
        if let Some(help) = arg.get_help().map(|value| value.to_string()) {
            arg = arg.help(translate_value(locale, &help));
        }
        if let Some(help) = arg.get_long_help().map(|value| value.to_string()) {
            arg = arg.long_help(translate_value(locale, &help));
        }
        arg
    });
    let names: Vec<String> = command
        .get_subcommands()
        .map(|sub| sub.get_name().to_string())
        .collect();
    for name in names {
        command = command.mut_subcommand(name, |sub| localize_one(sub, locale));
    }
    command
}

fn localize_after_help(locale: Locale, text: &str) -> String {
    if locale == Locale::ZhCn { return text.to_owned(); }
    static REVERSE: OnceLock<HashMap<String, String>> = OnceLock::new();
    let reverse = REVERSE.get_or_init(|| {
        let source = catalog(Locale::ZhCn);
        source.iter().map(|(key, value)| (value.clone(), key.clone())).collect()
    });
    reverse.get(text).map(|key| t(locale, key)).unwrap_or_else(|| text.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn locale_parse_covers_the_five_product_locales() {
        assert_eq!(Locale::parse("zh-CN"), Some(Locale::ZhCn));
        assert_eq!(Locale::parse("zh_TW"), Some(Locale::ZhTw));
        assert_eq!(Locale::parse("zh-Hant"), Some(Locale::ZhTw));
        assert_eq!(Locale::parse("en-US"), Some(Locale::EnUs));
        assert_eq!(Locale::parse("ja-JP"), Some(Locale::JaJp));
        assert_eq!(Locale::parse("ko-KR"), Some(Locale::KoKr));
        assert_eq!(Locale::parse("fr-FR"), None);
    }

    #[test]
    fn every_catalog_has_the_same_key_set() {
        let mut keys: Option<std::collections::BTreeSet<String>> = None;
        for locale in [Locale::ZhTw, Locale::EnUs, Locale::JaJp, Locale::KoKr] {
            let map = catalog(locale);
            let set: std::collections::BTreeSet<String> = map.keys().cloned().collect();
            if let Some(previous) = &keys {
                assert_eq!(previous, &set, "{} key set differs", locale.as_str());
            } else {
                keys = Some(set);
            }
            assert!(map.values().all(|value| !value.trim().is_empty()));
        }
    }
}
