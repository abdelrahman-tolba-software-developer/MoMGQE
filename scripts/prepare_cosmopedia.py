#!/usr/bin/env python3
"""Export the HuggingFace Cosmopedia ``stories`` corpus into MoMQGE's raw-text layout.

The ``momqge.data.build.build_dataset`` pipeline reads ``*.txt`` files under ``raw_dir`` and
splits each file into documents with a regex ``separator``. This script produces that layout
from ``HuggingFaceTB/cosmopedia`` (config ``stories``), which is a synthetic children's-story
corpus in the same spirit as TinyStories.

Why streaming and not ``load_dataset(..., num_proc=12)``: the full Cosmopedia repo is ~80 GB on
disk / ~143 GB in memory, so a non-streaming load would exhaust a laptop's disk and RAM. We pull
documents one at a time and write them into large batched files joined by a unique sentinel, so
each *whole* story stays one document (the default blank-line separator would otherwise shred a
story into paragraphs).

Usage::

    pip install datasets

    # 1. download + write raw text (estimate-only first is cheap), then
    python3 scripts/prepare_cosmopedia.py --max-stories 200000 --build

    # ... or two steps:
    python3 scripts/prepare_cosmopedia.py --max-stories 200000
    python3 scripts/train.py --build-data --raw-dir artifacts/raw \\
        --separator '::MOMQGE_DOC::' --train-tokenizer --variant C --seed 0

The ``--separator '::MOMQGE_DOC::'`` MUST match what this script writes; it is the whole-story
boundary, not a blank line.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterator, Optional

# Make the package importable when run as a plain script (no install step required).
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Boundary written between stories inside each batch file, and the regex that splits on it.
# Newlines around the sentinel are stripped by ``discover_documents``, so each story survives
# as exactly one document.
_DOC_SEP = "::MOMQGE_DOC::"
_SENTINEL = "\n" + _DOC_SEP + "\n"


def _stream_stories(max_stories: Optional[int], min_chars: int) -> Iterator[str]:
    """Yield story bodies from the Cosmopedia ``stories`` split via streaming (no local cache).

    Args:
        max_stories: Stop after this many documents; ``None`` consumes the whole split.
        min_chars: Stories shorter than this (after strip) are skipped.

    Yields:
        Raw story text (the ``text`` column), one per story.

    Raises:
        RuntimeError: If the ``datasets`` library is not installed.
    """
    try:
        from datasets import load_dataset  # noqa: PLC0415 - optional heavy import
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("the 'datasets' library is required: pip install datasets") from exc

    ds = load_dataset("HuggingFaceTB/cosmopedia", "stories", split="train", streaming=True)
    count = 0
    for row in ds:
        text = (row.get("text") or "").strip()
        if len(text) >= min_chars:
            yield text
            count += 1
            if max_stories is not None and count >= max_stories:
                break


def export(max_stories: Optional[int], out_dir: Path, per_file: int, min_chars: int) -> dict:
    """Stream stories to batched ``*.txt`` files and return size statistics.

    Args:
        max_stories: Cap on exported documents (``None`` = whole split).
        out_dir: Destination directory; cleared of stale ``*.txt`` first.
        per_file: Number of stories to pack into each output file.
        min_chars: Minimum story length kept.

    Returns:
        Dict with ``documents``, ``total_chars``, ``avg_chars``, ``files``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("*.txt"):
        stale.unlink()

    documents = 0
    total_chars = 0
    buffer: list[str] = []
    file_idx = 0

    def flush() -> None:
        nonlocal buffer, file_idx
        if not buffer:
            return
        (out_dir / f"cosmopedia_{file_idx:05d}.txt").write_text(_SENTINEL.join(buffer), encoding="utf-8")
        file_idx += 1
        buffer = []

    for story in _stream_stories(max_stories, min_chars):
        buffer.append(story)
        documents += 1
        total_chars += len(story)
        if len(buffer) >= per_file:
            flush()
    flush()

    avg = total_chars / documents if documents else 0
    return {"documents": documents, "total_chars": total_chars, "avg_chars": avg, "files": file_idx}


def main(argv: Optional[list[str]] = None) -> int:
    """Parse args, export raw text, optionally build the packed artifacts, and print the plan.

    Args:
        argv: Argument vector (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description="Export Cosmopedia stories for MoMQGE training.")
    parser.add_argument("--out-dir", default="artifacts/raw", help="Raw .txt output directory.")
    parser.add_argument("--max-stories", type=int, default=200_000, help="Cap stories (0 = all).")
    parser.add_argument("--per-file", type=int, default=5000, help="Stories per output file.")
    parser.add_argument("--min-chars", type=int, default=80, help="Drop stories shorter than this.")
    parser.add_argument("--build", action="store_true", help="Run build_dataset on the export.")
    parser.add_argument("--config", default=None, help="Config YAML for --build (defaults to reference).")
    parser.add_argument("--train-tokenizer", action="store_true", help="With --build, (re)train the BPE.")
    parser.add_argument("--estimate-only", action="store_true", help="Do not write files; just sample stats.")
    args = parser.parse_args(argv)

    max_stories = None if args.max_stories in (0, None) else args.max_stories

    if args.estimate_only:
        # Cheap: sample the first 2000 streamed stories to estimate per-story length.
        sample = list(_stream_stories(2000, args.min_chars))
        avg = sum(len(s) for s in sample) / max(len(sample), 1)
        print(f"[estimate] sampled {len(sample)} stories, avg {avg:.0f} chars "
              f"(~{avg/4:.0f} tokens/story at 4 chars/token)")
        print(f"[estimate] full 'stories' split is ~2.5M docs -> roughly "
              f"{2_500_000*avg/4/1e9:.2f}B tokens total. Subsample to fit.")
        return 0

    stats = export(max_stories, Path(args.out_dir), args.per_file, args.min_chars)
    est_tokens = stats["total_chars"] / 4.0  # 4 chars/token heuristic; real count comes from meta.json
    print(f"[export] {stats['documents']} stories -> {stats['files']} files under {args.out_dir}")
    print(f"[export] avg {stats['avg_chars']:.0f} chars/story | total {stats['total_chars']/1e6:.1f} MB text "
          f"| est {est_tokens/1e6:.1f}M tokens (4 chars/token heuristic)")

    if args.build:
        from momqge.config import load_config, resolve_variant
        from momqge.data import build_dataset, read_meta

        cfg = resolve_variant(load_config(args.config))
        meta = build_dataset(cfg, raw_dir=args.out_dir, separator=_DOC_SEP,
                             min_chars=args.min_chars, train_tokenizer=args.train_tokenizer)
        tok = meta["num_tokens"]["train"]
        tpb = cfg.training.tokens_per_step
        print(f"[build] V={meta['vocab_size']} | train_tokens={tok} | "
              f"epochs_to_budget={(tpb*cfg.training.max_steps)/max(tok,1):.2f} "
              f"(config wants {tpb*cfg.training.max_steps/1e9:.2f}B tokens over "
              f"{cfg.training.max_steps} steps)")
        print(f"[build] to consume {tok} train tokens once: "
              f"--steps {tok // tpb} (set training.max_steps accordingly)")
        print(f"[build] meta.json -> {read_meta(cfg.data.meta_path)['num_tokens']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
