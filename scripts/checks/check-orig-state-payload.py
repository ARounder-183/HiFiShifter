#!/usr/bin/env python3
"""Gate: the original-pitch tri-state must reach the editor (WP-3 / I-5).

Why this exists
---------------
The backend splits the original line into three states (Absent / Ready / Stale). If the
payload drops that field, the editor is back to one boolean and can only choose between
"draw the old line as if it were new" and "draw nothing at all". The user's symptom was
exactly the first one: stretch an item and the dashed reference line does not move.

Nothing about dropping a field is a compile error on the TypeScript side (it is
optional), so the wire contract has to be pinned from both ends:

  * `params::get_param_frames` (App) and `DocumentSession::read_authority_frames`
    (plug-in) must fill `orig_state` for the pitch parameter;
  * `ParamFramesPayload` must carry it;
  * the two renderers must decide the line's appearance through the one shared helper
    (`resolveOrigState`), so Canvas2D and WebGL cannot drift apart again.
"""
import os
import re
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

CHECKS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CHECKS_DIR)
from _rust_source import blank_test_modules, read_source, strip_comments_and_strings  # noqa: E402

REPO_ROOT = os.path.abspath(os.path.join(CHECKS_DIR, '..', '..'))
MODELS = os.path.join(REPO_ROOT, 'backend', 'hifishifter-kernel', 'src', 'models.rs')
PARAMS = os.path.join(REPO_ROOT, 'backend', 'hifishifter-kernel', 'src', 'editor', 'params.rs')
DOCUMENT = os.path.join(REPO_ROOT, 'backend', 'hifishifter-plugin', 'src', 'render',
                        'document.rs')
FRONTEND = os.path.join(REPO_ROOT, 'frontend', 'src', 'components', 'layout', 'pianoRoll')
HELPER = os.path.join(FRONTEND, 'origCurveState.ts')
RENDER = os.path.join(FRONTEND, 'render.ts')
SCENE = os.path.join(FRONTEND, 'panel', 'sceneBuilders.ts')


def rust(path):
    return strip_comments_and_strings(blank_test_modules(read_source(path)))


def main() -> int:
    problems = []

    models = rust(MODELS)
    if not re.search(r'pub\s+orig_state\s*:\s*Option\s*<\s*ParamOrigState\s*>', models):
        problems.append('models.rs: ParamFramesPayload must carry `orig_state: '
                        'Option<ParamOrigState>` -- without it the tri-state cannot '
                        'reach the editor')
    if 'pub enum ParamOrigState' not in models:
        problems.append('models.rs: ParamOrigState is missing')

    params = rust(PARAMS)
    if 'orig_state:' not in params:
        problems.append('params.rs: get_param_frames must fill orig_state for the pitch '
                        'parameter (the App wire is otherwise stuck on one boolean)')

    document = rust(DOCUMENT)
    if 'orig_state:' not in document:
        problems.append('render/document.rs: read_authority_frames must fill orig_state '
                        '-- that is the only parameter read path of the plug-in')

    if not os.path.exists(HELPER):
        problems.append('frontend: origCurveState.ts is missing (the single place that '
                        'turns the tri-state into an appearance)')
    else:
        helper = read_source(HELPER)
        for needle in ('export type ParamOrigStateKind', 'export function resolveOrigState'):
            if needle not in helper:
                problems.append('frontend/origCurveState.ts: missing ' + needle)

    for path, label in ((RENDER, 'render.ts'), (SCENE, 'sceneBuilders.ts')):
        if not os.path.exists(path):
            problems.append('frontend: missing ' + label)
            continue
        text = read_source(path)
        if 'resolveOrigState' not in text:
            problems.append('frontend/' + label + ': must decide the original line '
                            'through resolveOrigState, or the two renderers can differ '
                            'again')
        if 'analysisPending === true ?' in text:
            problems.append('frontend/' + label + ': decides the original line from '
                            '`analysisPending` directly; use resolveOrigState so the '
                            'tri-state wins over the "still assembling" flag')

    if problems:
        print('orig-state payload gate: FAILED')
        for problem in problems:
            print('  - ' + problem)
        return 1
    print('orig-state payload gate: ok')
    return 0


if __name__ == '__main__':
    sys.exit(main())
