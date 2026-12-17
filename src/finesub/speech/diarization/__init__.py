"""Speaker diarization: acoustic timeline from a vocal track.

One backend, importing no upstream framework: Nemotron-3 + vbx, plain torch over NVIDIA's
weights (`nemotron3_model.py`), clustering with the speaker embedding and PLDA that
`tools/diarizen_export/` produces. `backend.py` is the seam another backend would plug into;
`docs/plans/speaker-diarization-plan.md` (C1) says why no upstream framework.
"""
