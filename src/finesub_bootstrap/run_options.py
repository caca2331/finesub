"""The options a run takes, for the launcher to check a command line before the managed runtime exists.

The pipeline's own parser needs that runtime to import. `test_shell_commands.py` holds this list to the parser's, so
adding an option there means adding its name here.
"""

RUN_OPTIONS = frozenset(
    """
    -h -o -w --accept-flawed --asr --asr-aligner --asr-context --asr-decode-batch --asr-fallback --asr-overlap-cue
    --asr-queue-size --asr-repair --asr-rows --asr-stabilize-profile --asr-transcript --ass --batch-id
    --chat-condense --device --diarize --diarize-backend --diarize-max-speakers --diarize-split --download-workers
    --empty-cues --extra-info --extra-info-file --extra-style --filler-tier --gap --gap-fill --gpu-tier --help
    --knowledge --knowledge-root --lang-redecode --language --llm-continuity --llm-difficulty --llm-fast --llm-media
    --llm-model --llm-output-scale --llm-parallel-windows --llm-preset --llm-proofread --llm-proofread-inline
    --llm-retrieval --llm-video --log-level --manifest --max-parallel-tasks --max-replacements-per-window
    --max-retries-per-window --model --name --no-accept-flawed --no-asr-overlap-cue --no-ass --no-diarize-split
    --no-download-video --no-empty-cues --no-resume --no-separate --no-small-track-lanes --no-vad-silero-assist
    --no-word --output --postprocess-profile --qwen-verify --refined-srt --resume-batch --retry-failed --row-fill
    --separate --separator-rate --side-track --small-track-lanes --song-rescue --speaker-tracks --split-length-scale
    --squeeze-repair --stage --style --style-mode --task-artifact-dir --task-id --task-summary --test-profile
    --vad-silero-assist --word
    """.split()
)
