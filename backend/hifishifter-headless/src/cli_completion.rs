//! Shell-completion scripts for `hifs`.
//!
//! Each script delegates candidate generation to the hidden `hifs __complete`
//! subcommand, so the completion stays in sync with the clap command tree
//! without an extra dependency.

pub const SHELLS: &[&str] = &["bash", "zsh", "powershell", "fish"];

pub fn script(shell: &str) -> Option<&'static str> {
    match shell {
        "bash" => Some(BASH),
        "zsh" => Some(ZSH),
        "powershell" => Some(POWERSHELL),
        "fish" => Some(FISH),
        _ => None,
    }
}

const BASH: &str = r#"_hfs() {
  local IFS=$'\n'
  COMPREPLY=( $(hifs __complete -- "${COMP_WORDS[@]:1:COMP_CWORD}" 2>/dev/null) )
}
complete -o default -F _hfs hifs
"#;

const ZSH: &str = r#"#compdef hifs
_hfs() {
  local -a candidates
  candidates=("${(@f)$(hifs __complete -- "${words[@]:1}" 2>/dev/null)}")
  compadd -- "${candidates[@]}"
}
compdef _hfs hifs
"#;

const POWERSHELL: &str = r#"Register-ArgumentCompleter -Native -CommandName hifs -ScriptBlock {
    param($wordToComplete, $commandAst, $cursorPosition)
    $words = @($commandAst.CommandElements | ForEach-Object { $_.Extent.Text } | Select-Object -Skip 1)
    if ($words.Count -eq 0 -or $words[-1] -ne $wordToComplete) { $words += $wordToComplete }
    & hifs __complete -- @words 2>$null | ForEach-Object {
        [System.Management.Automation.CompletionResult]::new($_, $_, 'ParameterValue', $_)
    }
}
"#;

const FISH: &str = r#"complete -c hifs -f -a '(hifs __complete -- (commandline -opc)[2..-1] (commandline -ct) 2>/dev/null)'
"#;
