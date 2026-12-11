# praecise-audio-1: evaluation design (11 Dec 2026). Not marketed until this has run and met its bars.

praecise-audio-1 is assembled, not trained by Praecise: ffmpeg + librosa measures, and open CLAP music
weights (laion/larger_clap_music, weights Apache-2.0) served unchanged for the embedding. The only quality
run so far (2 Dec 2026) used 10 Commons tracks with artist as a proxy label: top-3 same-artist 5/9 (0.56)
against 0.42 at random, inside noise. No model has shown quality yet.

## What the owner needs to pick (OWNER ITEM)
At least 24 tracks the owner has the right to use for testing (own catalogue, or licensed for it), as:
1. Twelve SIMILARITY TRIPLETS (anchor, a track the owner judges similar, a track the owner judges not similar),
   with a one-line reason each. 36 slots; a track may be reused across triplets.
2. For 12 of those tracks: tempo in BPM from the DAW session or the release metadata, musical key, and
   integrated loudness from the mastering notes (LUFS) if known.
3. Three pairs of the SAME recording in two encodings or masters (e.g. WAV and MP3 320, or two masters),
   to test that the embedding treats them as near-identical.
No private artist or user data beyond what the owner chooses to give; recordings stay on Praecise machines and
are deleted after the run (retention `delete_on_done`).

## Pre-registered bars (to be committed before the run)
- Similarity: triplet accuracy (sim(anchor, similar) > sim(anchor, other)) >= 10 of 12, and above a plain
  baseline (chroma + MFCC mean vectors with cosine) by >= 2 triplets.
- Same recording: cosine >= 0.95 for all three pairs; every other pair in the set below the lowest of them.
- Measures: tempo within 2 % (or exactly half/double, reported separately) on >= 10 of 12; key exact or
  relative major/minor on >= 9 of 12; loudness within 1 LU where the owner gave LUFS.
- Report: all numbers with exact binomial 95 % intervals; with 12 items the interval is wide, so a pass is
  "fit to describe", not "state of the art".

## Licence question (OWNER ITEM, blocks any sale)
CLAP's code is CC0 and the music weights' card says Apache-2.0, but the training-data terms (LAION audio
sets, AudioSet-derived clips) are not confirmed. Before praecise-audio-1 is priced or marketed, the owner
(or counsel) must decide whether serving embeddings from these weights commercially is acceptable, or a
model trained on licensed audio replaces it.
