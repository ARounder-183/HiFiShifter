#!/usr/bin/env python3
"""Gate: pitch_edit is a user target, not a derived copy of pitch_orig.

VocalShifter import wrote pitch_edit == pitch_orig. A read-path "legacy dense
normalisation" then compared each frame with pitch_orig and zeroed the whole curve
on the first get_param_frames call, making pitch_edit_user_modified false and the
parameter line disappear.

Rules:
  * ensure_params_for_root (a read path) must not write pitch_edit values;
  * is_edited_value's pitch_edit branch must not compare against orig;
  * migrate_legacy_dense_pitch_edit must exist and only the load migration may clear.
"""
import os
import re
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

CHECKS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CHECKS_DIR)
from _rust_source import read_source, strip_comments_and_strings  # noqa: E402

REPO_ROOT = os.path.abspath(os.path.join(CHECKS_DIR, '..', '..'))
PARAMS_RS = os.path.join(REPO_ROOT, 'backend', 'hifishifter-kernel', 'src', 'state', 'params.rs')
PARAM_EDIT_RS = os.path.join(REPO_ROOT, 'backend', 'hifishifter-kernel', 'src', 'editor', 'param_edit.rs')


def function_body(src, name):
    match = re.search(r'\bfn\s+' + re.escape(name) + r'\s*\(', src)
    if match is None:
        return None
    brace = src.find('{', match.end())
    if brace == -1:
        return None
    depth = 0
    for index in range(brace, len(src)):
        if src[index] == '{':
            depth += 1
        elif src[index] == '}':
            depth -= 1
            if depth == 0:
                return src[brace:index]
    return None


def main() -> int:
    problems = []

    params = strip_comments_and_strings(read_source(PARAMS_RS))
    body = function_body(params, 'ensure_params_for_root')
    if body is None:
        problems.append('state/params.rs: ensure_params_for_root not found')
    else:
        if 'pitch_edit_user_modified =' in body:
            problems.append('ensure_params_for_root must not recompute pitch_edit_user_modified')
        if re.search(r'pitch_edit\s*\[[^\]]+\]\s*=\s*0\.0', body):
            problems.append('ensure_params_for_root must not zero pitch_edit values')
        if 'pitch_edit.fill(' in body:
            problems.append('ensure_params_for_root must not fill pitch_edit')
    if 'fn migrate_legacy_dense_pitch_edit' not in params:
        problems.append('state/params.rs: missing the load-time dense pitch migration')
    stretch = function_body(params, 'stretch_linked_params_in_root_range') or ''
    if 'pitch_edit.iter().any(' not in stretch:
        problems.append('stretch_linked_params_in_root_range must judge edits by > 0, not by |edit-orig|')

    param_edit = read_source(PARAM_EDIT_RS)
    edited = function_body(param_edit, 'is_edited_value')
    if edited is None:
        problems.append('editor/param_edit.rs: is_edited_value not found')
    else:
        pitch_at = edited.find('"pitch_edit"')
        if pitch_at != -1:
            branch = edited[pitch_at:pitch_at + 400]
            if 'orig' in branch:
                problems.append('is_edited_value pitch_edit branch must not consult orig')
            if 'value > 0.0' not in branch:
                problems.append('is_edited_value pitch_edit branch must be value > 0.0')
        else:
            problems.append('is_edited_value: missing pitch_edit branch')

    if problems:
        print('pitch_edit is a user target, not a copy of pitch_orig:')
        for problem in problems:
            print('  ' + problem)
        return 1
    print('pitch edit identity gate: clean')
    return 0


if __name__ == '__main__':
    sys.exit(main())
