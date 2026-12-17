"""Side tracks (旁轨): read-only background a correction window is shown beside the transcript.

Modules:

- ``tracks``      -- the side-track file (format, reading and writing, the `add` command), a window's slice and
                     its weight against the quality cap; ``python -m finesub.llm.side_tracks`` runs its command.
- ``chat``        -- chat tracks (弹幕) converted from a live chat, danmaku XML or ``@author:`` subtitles.
- ``condense``    -- condensing a task's chat before its windows are cut.
- ``media_check`` -- the check on `media` lines that break the rule's own premise.

Import from the submodules directly (``from finesub.llm.side_tracks.tracks import ...``);
this package intentionally re-exports nothing.
"""
