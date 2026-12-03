# StreamVoiceAnon baseline

[StreamVoiceAnon](https://github.com/Plachtaa/StreamVoiceAnon) (base, not the "+"
variants), wrapped for the shared Stream-SAUNA evaluation. The upstream code
is installed from its git repository at the commit pinned in
[`sva_baseline/upstream.json`](sva_baseline/upstream.json); its weights come
from `Plachta/StreamVoiceAnon` at a pinned revision, with sha256 checks.

It needs torch 2.4 and Hydra, so it has its own venv and nothing in the main
repo venv imports it. The venv installs `anonbench` without extras, only to
read packs and write outputs in the evaluation format (`anonbench.eval.protocol`).

## Setup

```bash
baselines/streamvoiceanon/setup_env.sh     # -> baselines/streamvoiceanon/.venv (~5 GB)
```

## Inference

Same contract as `starvc.inference.StarVC`. Inference needs a CUDA GPU.

```python
from sva_baseline import StreamVoiceAnon
sva = StreamVoiceAnon.from_pretrained()          # 44.1 kHz mono in and out
sva.set_target(ref_wav)
out = sva.convert(src_wav, seed_id="utt-001")    # seed_id: upstream's per-utterance seeding
```

Inference uses upstream's simulated-streaming path with upstream's evaluation
protocol (`resources/protocol.json`):
- 2-frame decoder delay and 3-frame chunks, so the algorithmic latency is
  (3 + 2) × 2048 / 44100 ≈ 232 ms
- alpha 0.9 noise mixing on the speaker vectors

`from_pretrained(checkpoint=..., content_encoder=...)` swaps in retrained
weights (safetensors or plain state dicts). The frozen helpers (Firefly codec,
CAMPPlus, Spark speaker encoder) always use the pinned files.

## Evaluation

The trial files are built once, in the main repo venv (see `anonbench/eval/trials.py`).
Then, on a GPU node:

```bash
source local.env
SVA=baselines/streamvoiceanon/.venv/bin/python
for p in vpc emo; do
  $SVA -m sva_baseline.generate --trials $STARVC_DATA/eval/trials/$p.json \
      --out $STARVC_DATA/eval/sva-pretrained/$p --compile
done
# Score in the main repo venv, together with the other systems:
.venv/bin/python -m anonbench.eval.score --trials $STARVC_DATA/eval/trials/vpc.json \
    --runs $STARVC_DATA/eval/starvc-exp007/vpc $STARVC_DATA/eval/sva-pretrained/vpc \
    --table $STARVC_DATA/eval/vpc.md
```

Notes on the generator:
- `--compile` matches upstream's timing setup and is the right setting for
  reported RTF. Compiling takes a few minutes once.
- Without `--compile`, inference runs at about 0.6× real time on one GPU.

Short references: references under 2.97 s (64 frames) are repeated until
they cover one decode window (`StreamVoiceAnon.pad_reference`). Without this,
upstream's stream start crashes on them (about 15% of our trials). This is the
same concatenation that upstream's multi-reference mode uses.

## Training on LibriTTS-R

`upstream_training/` is upstream's `training/streamvoiceanon`, copied in
**unmodified** at the pinned commit (Apache-2.0, see its `LICENSE`). The driver
[`sva_baseline/training/run.py`](sva_baseline/training/run.py) runs upstream's
own training step (`_process_batch`) and adds what upstream lacks.

**Data:**
- The packs replace the Emilia stream. They go through upstream's
  `PseudoDataset` and `collate`: resampling to 44.1 kHz, Whisper text tokens,
  0.5–30 s filter.
- Each rank and each worker reads its own shard. Upstream gives every GPU the
  same stream.

**Validation and checkpoints:**
- dev_clean validation loss on a fixed 400-utterance subset.
- `export/` holds the best step as safetensors.
- Early stopping (patience 5) and a `--max-steps` cap.
- Resume from `last.pt`.
- `meta.json` records status, git commit, GPU type and GPU-hours.

**Training rows:**

```bash
baselines/streamvoiceanon/launch.sh b1   # AR model only, upstream content encoder
baselines/streamvoiceanon/launch.sh b2   # content encoder from scratch, then AR model on it
```

Each stage gets one 4-GPU node, batch 16 per GPU, the upstream optimizer and
learning rate, at most 100k steps, and validation every 2k steps. Runs are
written to `$STARVC_DATA/runs/baselines/sva-b{1,2}/`. Relaunching resumes a run.
Evaluate a finished row with
`generate.py --checkpoint <arvc>/export/arvc.safetensors --content-encoder <asr>/export/content_encoder.safetensors`.
For B1, omit `--content-encoder`.

**Weight compatibility check:**
`python -m sva_baseline.training.check_compat --out DIR --wav SRC --ref REF`
loads the pinned weights into the training models and exports them like the
driver does. It then checks that the adapter output is bit-identical to the
pinned weights' output; this check passes.

## Licenses

Upstream inference code is MIT and the original training code is Apache-2.0
(see upstream `LICENSE`, `NOTICE`, `LICENSES/`). For the weights, see the
Hugging Face model card.

## Experiments

Variants (for example a different content-encoder flow) go in
[`experiments/`](experiments/README.md), one folder each; `upstream_training/`
is never edited.
