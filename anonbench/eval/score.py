"""Scoring step: metrics for any generation output (anonbench.eval.protocol format).

    python -m anonbench.eval.score --trials $STARVC_DATA/eval/trials/vpc.json \
        --runs $STARVC_DATA/eval/starvc-exp007/vpc $STARVC_DATA/eval/sva-pretrained/vpc \
        --table $STARVC_DATA/eval/vpc.md

All runs must come from the given trials file. Metrics per protocol (default
set; pick others with --metrics):

  vpc  asr  WER, CER (Whisper-large-v3; test split)  [WER-Text: StarVC's own text]
       asv  SECS-DAST(-src), EER-ignorant, EER-lazy, LID (ALID, PDR, LID+, LID_max)
  emo  asr  WER, CER (all IEMOCAP utterances)
       emo  UAR, MED (emotion2vec_plus_large)
  optional: secs  SECS-Res(-src) (Resemblyzer)
  always:   RTF (sum gen_seconds / sum seconds_in), latency_ms (null = offline)

See anonbench.eval.metrics.* for the definitions. The row "source" scores the
unconverted audio. Each run directory gets ``scores.json`` (summary) and
``scores_items.jsonl`` (per utterance); model outputs are cached (see
anonbench.eval.metrics) so adding a run only computes the new outputs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from anonbench.eval.metrics import Context, Run
from anonbench.eval.protocol import load_outputs
from anonbench.eval.trials import load_trials


def _metrics() -> dict[str, Callable[[Context], dict[str, dict[str, Any]]]]:
    from anonbench.eval.metrics import asr, emotion, speaker

    return {"asr": asr.score, "asv": speaker.asv, "secs": speaker.secs, "emo": emotion.score}


DEFAULT_METRICS = {"vpc": ("asr", "asv"), "emo": ("asr", "emo")}
COLUMNS = ["WER", "CER", "WER-Text", "SECS-Res", "SECS-DAST", "SECS-DAST-src", "EER-ignorant", "EER-lazy",
           "ALID", "PDR", "LID+", "LID_max", "UAR", "MED", "RTF", "latency_ms"]


def format_table(rows: dict[str, dict[str, Any]]) -> str:
    """Markdown table with the COLUMNS that any row has."""
    cols = [c for c in COLUMNS if any(c in r for r in rows.values())]

    def cell(v):
        if v is None:  # latency_ms None = offline system; LID+ None = no positive LID
            return "-"
        if isinstance(v, float):
            return "nan" if np.isnan(v) else f"{v:.3f}"
        return str(v)

    lines = ["| system | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for name, r in rows.items():
        cells = [cell(r[c]) if c in r else "" for c in cols]
        if "latency_ms" in r and r["latency_ms"] is None:
            cells[cols.index("latency_ms")] = "offline"
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def load_runs(trials: dict[str, Any], trials_path: Path, run_dirs: list[str | Path]) -> list[Run]:
    required = [it["id"] for it in trials["items"] if it["role"] == "trial"]
    runs: list[Run] = []
    for d in run_dirs:
        d = Path(d)
        meta, rows = load_outputs(d)
        if meta["protocol"] != trials["protocol"] or Path(meta["trials"]).resolve() != trials_path:
            raise SystemExit(f"{d} was generated from {meta['trials']}, not {trials_path}")
        missing = [i for i in required if i not in rows]
        if missing:
            raise SystemExit(f"{d}: {len(missing)} trial items not generated (e.g. {missing[0]})")
        if any(r.name == meta["system"] for r in runs):
            raise SystemExit(f"two runs named {meta['system']!r}; pass --system when generating")
        runs.append(Run(meta["system"], d, meta, rows))
    return runs


def score_runs(
    trials: str | Path,
    run_dirs: list[str | Path],
    *,
    metrics: list[str] | None = None,
    table_path: str | Path | None = None,
    batch_size: int = 16,
    asr_model: str = "openai/whisper-large-v3",
    dast_preset: str | None = None,
    device: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Score generation outputs; returns {"source" or system: metrics}."""
    import torch

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    trials_path = Path(trials).resolve()
    t = load_trials(trials_path)
    runs = load_runs(t, trials_path, run_dirs)
    names = list(metrics or DEFAULT_METRICS[t["protocol"]])
    plugins = _metrics()
    unknown = set(names) - set(plugins)
    if unknown:
        raise SystemExit(f"unknown metrics {sorted(unknown)}; choose from {sorted(plugins)}")

    ctx = Context(t, trials_path, runs, device,
                  {"batch_size": batch_size, "asr_model": asr_model, "dast_preset": dast_preset})
    table: dict[str, dict[str, Any]] = {"source": {}}
    for r in runs:
        table[r.name] = {}
    for name in names:
        for row, values in plugins[name](ctx).items():
            table[row].update(values)

    for r in runs:
        rows = list(r.rows.values())
        table[r.name]["RTF"] = sum(x["gen_seconds"] for x in rows) / max(sum(x["seconds_in"] for x in rows), 1e-9)
        table[r.name]["latency_ms"] = r.meta["algorithmic_latency_ms"]
        table[r.name]["causal"] = r.meta["causal"]
        table[r.name]["batch_size"] = r.meta["batch_size"]
        summary = {r.name: table[r.name], "source": table["source"], "trials": str(trials_path),
                   "protocol": t["protocol"], "metrics": names, "num_items": len(t["items"]),
                   "dast_preset": dast_preset, "asr_model": asr_model}
        (r.dir / "scores.json").write_text(json.dumps(summary, indent=1))
        by_id = {it["id"]: it for it in t["items"]}
        with open(r.dir / "scores_items.jsonl", "w") as f:
            for item_id, rec in ctx.records.get(r.name, {}).items():
                out = r.rows[item_id]
                f.write(json.dumps({"id": item_id, "role": by_id[item_id]["role"], "split": by_id[item_id]["split"],
                                    "ref": by_id[item_id]["text"], "text": out.get("text"), **rec,
                                    "seconds_in": out["seconds_in"], "seconds_out": out["seconds_out"]}) + "\n")

    md = format_table(table)
    print(md)
    print(json.dumps(table, indent=1))
    if table_path:
        Path(table_path).parent.mkdir(parents=True, exist_ok=True)
        Path(table_path).write_text(f"Protocol: {t['protocol']} ({trials_path})\n\n{md}\n")
    return table


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trials", required=True)
    p.add_argument("--runs", nargs="*", default=[], help="generation output directories (none: source row only)")
    p.add_argument("--metrics", nargs="+", default=None, help="default: per protocol (vpc: asr asv; emo: asr emo)")
    p.add_argument("--table", default=None, help="also write a markdown table here")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--asr-model", default="openai/whisper-large-v3")
    p.add_argument("--dast-preset", default=None, help="DAST checkpoint preset (default: anonbench.eval.dast.DEFAULT_PRESET)")
    a = p.parse_args()
    score_runs(a.trials, a.runs, metrics=a.metrics, table_path=a.table, batch_size=a.batch_size,
               asr_model=a.asr_model, dast_preset=a.dast_preset)


if __name__ == "__main__":
    main()
