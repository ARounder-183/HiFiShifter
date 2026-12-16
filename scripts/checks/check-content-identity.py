#!/usr/bin/env python3
"""A clip's content identity has exactly one definition and one writer.

[Why this gate exists] The pitch/level cache is keyed by "which content is this".
That key used to be assembled by every caller from three Clip fields
(source_path / content_id / source_file_fingerprint). Those fields are
view-dependent: the editor view carries the path of the materialised analysis
copy, the render view carries the ARA source persistentID (not a path at all).
The same content therefore produced two cache keys while the cache has one slot
-- analysis wrote under key A, the renderer read key B, and every clip reported
"no usable source F0 (f0=0)" on every round while the parameter lines looked
perfectly fine.

The fix is structural: one value object (ClipContentIdentity), one hashing site,
and a small allowlist of publish points. These rules keep it that way:

  A. The key namespace prefix "clip_pitch_v" appears exactly once in the backend
     (inside content_pitch_key) -- no second hashing site can appear.
  B. build_clip_pitch_key must not come back: it took a &Clip and read the
     view-dependent fields, which is the defect itself.
  C. ClipContentIdentity may only be *constructed* at the publish points, and
     content_identity may only be *assigned* in the model or at those points.

Exit code: 0 = compliant, 1 = violations found.
"""

from __future__ import annotations

import pathlib
import re
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

ROOT = pathlib.Path(__file__).resolve().parents[2] / 'backend'
SKIP_DIRS = {'target', 'third_party', 'node_modules'}

# A. one hashing site.
KEY_PREFIX = 'clip_pitch_v'

# B. the old constructor must stay deleted.
FORBIDDEN = {'build_clip_pitch_key'}

# C. where the identity may be built / written.
#    * state/model.rs          -- the type, its constructors and the fallback
#    * editor/assembly.rs      -- ARA publish point (one clip per host item)
#    * editor/session/import.rs-- Capture publish point (content fingerprints)
#    * editor/session/analysis.rs -- test fixtures / session assembly
#    * state/clips.rs, state/midi.rs, state/takes.rs -- clip editing paths that
#      carry the take's identity through a split / glue / bake
CONSTRUCT_ALLOWLIST = {
    'hifishifter-kernel/src/state/model.rs',
    'hifishifter-kernel/src/editor/assembly.rs',
    'hifishifter-plugin/src/editor/session/import.rs',
}
WRITE_ALLOWLIST = CONSTRUCT_ALLOWLIST | {
    'hifishifter-kernel/src/state/clips.rs',
    'hifishifter-kernel/src/state/midi.rs',
    'hifishifter-kernel/src/state/takes.rs',
    'hifishifter-plugin/src/render/extension/capture.rs',
}

CONSTRUCT = re.compile(r'ClipContentIdentity::(for_ara_source|for_capture|for_file|from_published_token)\s*\(')
WRITE = re.compile(r'(?:\.content_identity\s*=|set_content_identity\s*\()')
TEST_MOD = re.compile(r'#\[cfg\(test\)\]')


def sources() -> list[pathlib.Path]:
    found: list[pathlib.Path] = []
    for path in ROOT.rglob('*.rs'):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        found.append(path)
    return found


def relative(path: pathlib.Path) -> str:
    return path.relative_to(ROOT).as_posix()


def production_text(text: str) -> str:
    """Drop the #[cfg(test)] tail -- fixtures may build identities freely."""
    match = TEST_MOD.search(text)
    return text[: match.start()] if match else text


def main() -> int:
    violations: list[str] = []
    prefix_hits: list[str] = []
    for path in sources():
        text = path.read_text(encoding='utf-8', errors='replace')
        where = relative(path)
        for match in re.finditer(KEY_PREFIX, text):
            line = text.count('\n', 0, match.start()) + 1
            prefix_hits.append(f'{where}:{line}')
        live = production_text(text)
        for name in FORBIDDEN:
            if name in live:
                line = live.count('\n', 0, live.index(name)) + 1
                violations.append(
                    f'{where}:{line}: {name} is back -- it reads view-dependent clip fields'
                )
        for match in CONSTRUCT.finditer(live):
            if where not in CONSTRUCT_ALLOWLIST:
                line = live.count('\n', 0, match.start()) + 1
                violations.append(
                    f'{where}:{line}: content identity constructed outside a publish point'
                )
        for match in WRITE.finditer(live):
            if where not in WRITE_ALLOWLIST:
                line = live.count('\n', 0, match.start()) + 1
                violations.append(
                    f'{where}:{line}: content identity written outside the allowlist'
                )

    if len(prefix_hits) != 1:
        violations.append(
            'the key namespace prefix appears '
            + str(len(prefix_hits))
            + ' times (expected exactly 1, inside content_pitch_key): '
            + ', '.join(prefix_hits)
        )

    if violations:
        print('content identity violations:')
        for violation in violations:
            print('  ' + violation)
        print()
        print('See the header of this script: one identity, one hashing site, one publish point.')
        return 1

    print(f'content identity ok ({len(sources())} files scanned)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
