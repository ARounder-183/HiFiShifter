#!/usr/bin/env python3
"""Gate: a static track parameter survives the display composition.

Three settings decide whether the breath / tension / growl effects exist at all:
`breath_enabled` (the separation switch), `synth_mode` and the effect gates. They are
"track settings", not curves: they do not live on the frame grid and do not change with
clip geometry. The display composition nevertheless rebuilt the whole
`TrackParamsState` from the analysis baseline, and `RootBaseline::display` finished
with `..Default::default()` -- which silently means "every other field is the default
value", `extra_params` included.

Every commit then wrote the composed view back into the edit authority
(`accept_workspace_edits_with_groups`), so the switch the user had just turned on was
erased by the very next submission. `gate_hifigan_effect_curves` could not read
`breath_enabled` and stripped `breath_gain` / `hifigan_tension` / `hifigan_growl`
together. The field report was exactly that: "every parameter related to breath
separation does nothing".

Four places must agree, and none of them is a compile error:

  1. `RootBaseline::display` carries `extra_params` into the view it returns.
  2. `compose_clip_params` carries it on into the clip-local arrays the renderer reads.
  3. `compose_param_view_with` feeds the edit authority's value into the baseline
     (the cached baseline is keyed on analysis x layout, so its copy goes stale) and
     reads the composed result back.
  4. `merge_params` merges the three states (set / removed / not mentioned) instead of
     cloning the incoming map, which would drop every key the client did not mention.

Modeled on check-clip-pitch-emit.py: same exit style, and it proves it can still fail
before trusting its own verdict.
"""
import os
import re
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

CHECKS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(CHECKS_DIR, '..', '..'))
AUTHORITY = os.path.join(
    REPO_ROOT, 'backend', 'hifishifter-kernel', 'src', 'editor', 'param_authority.rs'
)
DOCUMENT = os.path.join(
    REPO_ROOT, 'backend', 'hifishifter-plugin', 'src', 'render', 'document.rs'
)
CHANNEL = os.path.join(REPO_ROOT, 'backend', 'hifishifter-plugin', 'src', 'state_channel.rs')


def strip_comments_and_strings(src):
    out = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        if c == '/' and i + 1 < n and src[i + 1] == '/':
            j = src.find('\n', i)
            j = n if j == -1 else j
            out.append(' ' * (j - i))
            i = j
            continue
        if c == '/' and i + 1 < n and src[i + 1] == '*':
            j = src.find('*/', i + 2)
            j = n if j == -1 else j + 2
            out.append(''.join(ch if ch == '\n' else ' ' for ch in src[i:j]))
            i = j
            continue
        if c == '"':
            j = i + 1
            while j < n:
                if src[j] == '\\':
                    j += 2
                    continue
                if src[j] == '"':
                    j += 1
                    break
                j += 1
            out.append(''.join(ch if ch == '\n' else ' ' for ch in src[i:j]))
            i = j
            continue
        out.append(c)
        i += 1
    return ''.join(out)


def strip_test_modules(src):
    lines = src.splitlines(keepends=True)
    out = []
    skipping = False
    depth = 0
    pending = False
    for line in lines:
        if not skipping and line.strip() == '#[cfg(test)]':
            pending = True
            out.append('\n' if line.endswith('\n') else '')
            continue
        if pending and not skipping:
            if re.match(r'\s*(pub\(crate\)\s+)?mod\s+\w+\s*\{', line):
                skipping = True
                depth = line.count('{') - line.count('}')
                pending = False
                out.append('\n' if line.endswith('\n') else '')
                continue
            pending = False
        if skipping:
            depth += line.count('{') - line.count('}')
            if depth <= 0:
                skipping = False
            out.append('\n' if line.endswith('\n') else '')
            continue
        out.append(line)
    return ''.join(out)


def function_body(src, name):
    match = re.search(r'\bfn\s+' + re.escape(name) + r'\s*[<(]', src)
    if not match:
        return None
    index = src.find('{', match.end())
    if index < 0:
        return None
    depth = 0
    for cursor in range(index, len(src)):
        if src[cursor] == '{':
            depth += 1
        elif src[cursor] == '}':
            depth -= 1
            if depth == 0:
                return src[index + 1:cursor]
    return None


def violations(authority, document, channel):
    found = []
    body = function_body(authority, 'display')
    if body is None:
        found.append('RootBaseline::display not found (the gate would scan nothing)')
    elif 'extra_params' not in body:
        found.append(
            'RootBaseline::display rebuilds the view without carrying extra_params; '
            'every commit will erase the static track parameters'
        )
    clip = function_body(authority, 'compose_clip_params')
    if clip is None:
        found.append('compose_clip_params not found')
    elif not re.search(r'out\.extra_params\s*=', clip):
        found.append(
            'compose_clip_params does not hand extra_params to the clip-local arrays '
            'the renderer reads'
        )
    view = function_body(document, 'compose_param_view_with')
    if view is None:
        found.append('compose_param_view_with not found')
    else:
        if not re.search(r'baseline\.extra_params\s*=', view):
            found.append(
                'compose_param_view_with does not feed the edit authority into '
                'baseline.extra_params (the cached baseline copy goes stale)'
            )
        if 'view.params.extra_params' not in view:
            found.append(
                'compose_param_view_with does not read the composed extra_params back'
            )
    merge = function_body(channel, 'merge_params')
    if merge is None:
        found.append('EditState::merge_params not found')
    elif 'extra_params_removed' not in merge:
        found.append(
            'merge_params does not merge the three states: a client that submits a '
            'subset of the keys will erase the rest'
        )
    return found


GOOD_AUTHORITY = '''
pub fn display(&self) -> TrackParamsState {
    let mut params = TrackParamsState { extra_params: self.extra_params.clone(), ..Default::default() };
    params
}
pub fn compose_clip_params(view: &RootParamView, clip: &Clip, fp: f64) -> TrackParamsState {
    let mut out = TrackParamsState::default();
    out.extra_params = view.params.extra_params.clone();
    out
}
'''
BAD_DISPLAY = '''
pub fn display(&self) -> TrackParamsState {
    let mut params = TrackParamsState { ..Default::default() };
    params
}
pub fn compose_clip_params(view: &RootParamView, clip: &Clip, fp: f64) -> TrackParamsState {
    let mut out = TrackParamsState::default();
    out.extra_params = view.params.extra_params.clone();
    out
}
'''
BAD_CLIP = '''
pub fn display(&self) -> TrackParamsState {
    let mut params = TrackParamsState { extra_params: self.extra_params.clone(), ..Default::default() };
    params
}
pub fn compose_clip_params(view: &RootParamView, clip: &Clip, fp: f64) -> TrackParamsState {
    let mut out = TrackParamsState::default();
    out
}
'''
GOOD_DOCUMENT = '''
pub(crate) fn compose_param_view_with(&self, timeline: &TimelineState, edits: &EditState, root: &str) -> RootParamView {
    let mut baseline = self.baseline_for(root, timeline);
    baseline.extra_params = edits.params.get(root).map(|p| p.extra_params.clone()).unwrap_or_default();
    let view = compose_root_view(root, &edits.authority, &baseline, 0);
    debug_assert!(view.params.extra_params.len() == baseline.extra_params.len());
    view
}
'''
BAD_DOCUMENT = '''
pub(crate) fn compose_param_view_with(&self, timeline: &TimelineState, edits: &EditState, root: &str) -> RootParamView {
    let mut baseline = self.baseline_for(root, timeline);
    let view = compose_root_view(root, &edits.authority, &baseline, 0);
    view
}
'''
GOOD_CHANNEL = '''
pub fn merge_params(&self, host: &TimelineState, params: &BTreeMap<String, TrackParamsState>, tracks: &[Track], base: u64) -> Result<Self, String> {
    for key in &incoming.extra_params_removed { entry.extra_params.remove(key); }
    for (key, value) in &incoming.extra_params { entry.extra_params.insert(key.clone(), *value); }
    Ok(merged)
}
'''
BAD_CHANNEL = '''
pub fn merge_params(&self, host: &TimelineState, params: &BTreeMap<String, TrackParamsState>, tracks: &[Track], base: u64) -> Result<Self, String> {
    entry.extra_params = incoming.extra_params.clone();
    Ok(merged)
}
'''


def self_test():
    if violations(GOOD_AUTHORITY, GOOD_DOCUMENT, GOOD_CHANNEL):
        raise SystemExit('check-effect-params-survive-compose: self-test failed (clean shape flagged)')
    if not violations(BAD_DISPLAY, GOOD_DOCUMENT, GOOD_CHANNEL):
        raise SystemExit('check-effect-params-survive-compose: self-test failed (display without extra_params accepted)')
    if not violations(BAD_CLIP, GOOD_DOCUMENT, GOOD_CHANNEL):
        raise SystemExit('check-effect-params-survive-compose: self-test failed (clip slice without extra_params accepted)')
    if not violations(GOOD_AUTHORITY, BAD_DOCUMENT, GOOD_CHANNEL):
        raise SystemExit('check-effect-params-survive-compose: self-test failed (composition without the authority accepted)')
    if not violations(GOOD_AUTHORITY, GOOD_DOCUMENT, BAD_CHANNEL):
        raise SystemExit('check-effect-params-survive-compose: self-test failed (whole-clone merge accepted)')


def main():
    self_test()
    for path in (AUTHORITY, DOCUMENT, CHANNEL):
        if not os.path.isfile(path):
            raise SystemExit(f'check-effect-params-survive-compose: missing {path}')
    with open(AUTHORITY, encoding='utf-8') as handle:
        authority = strip_test_modules(strip_comments_and_strings(handle.read()))
    with open(DOCUMENT, encoding='utf-8') as handle:
        document = strip_test_modules(strip_comments_and_strings(handle.read()))
    with open(CHANNEL, encoding='utf-8') as handle:
        channel = strip_test_modules(strip_comments_and_strings(handle.read()))
    problems = violations(authority, document, channel)
    if problems:
        print('static track parameter violations:')
        for problem in problems:
            print(f'  {problem}')
        print('')
        print('A static track parameter is a track setting, not a curve: it must be carried')
        print('through every display composition, not rebuilt from the analysis baseline.')
        return 1
    print('effect params survive compose: clean')
    return 0


if __name__ == '__main__':
    sys.exit(main())
