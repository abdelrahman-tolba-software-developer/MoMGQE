#!/usr/bin/env python3
"""Config-driven end-to-end training driver for MoMQGE (docs/03).

Turns a raw text corpus into a trained checkpoint in one command:

    python3 scripts/train.py --build-data --raw-dir artifacts/raw \\
        --steps 2000 --eval-interval 200 --variant C --seed 0

Flow (docs/03 §1, §11): load + resolve config -> seed every RNG -> ensure the packed dataset
artifacts (building them from ``*.txt`` if requested or missing) -> align the model vocabulary
to the trained tokenizer -> build model + :class:`Trainer` -> optional resume -> train with
periodic validation, JSONL telemetry, and checkpoints -> write the final checkpoint and the run
manifest.

The precision-stage curriculum is a DRIVER concern, so it is expressed as flags rather than config:

    python3 scripts/train.py --steps 5000 --temperature 2.0 --temperature-final 0.5 --hard-at-step 4000

anneals ``tau`` from 2.0 to 0.5 across the first 4000 optimizer steps and then switches the expert
mixture to one-hot selection (Stage 4). The library only offers
``Trainer.set_precision_stage(hard=..., temperature=...)``.

This is an application-layer script, so importing ``torch`` here is expected; the package root
``momqge`` stays torch-free.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

# Make the package importable when run as a plain script (no install step required).
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from momqge.config import apply_overrides, load_config, resolve_variant
from momqge.data import build_dataset, load_token_array, load_tokenizer, read_meta
from momqge.data.dataset import PackedDataset
from momqge.models import build_model
from momqge.training import Trainer
from momqge.training.checkpoint import build_manifest, write_manifest
from momqge.utils.logging import JsonlMetricWriter, get_logger
from momqge.utils.seeding import seed_everything

_LOGGER = get_logger("momqge.train")


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Argument list; ``None`` uses ``sys.argv``.

    Returns:
        The parsed namespace.
    """
    parser = argparse.ArgumentParser(description="Train a MoMQGE run (docs/03).")
    parser.add_argument("--config", default=None, help="path to a YAML config (defaults to packaged default.yaml)")
    parser.add_argument("--variant", choices=["A", "B", "C"], default=None, help="expert inventory (docs/04 §9.3)")
    parser.add_argument("--seed", type=int, default=None, help="run seed (overrides config)")
    parser.add_argument("--steps", type=int, default=None, help="max optimizer steps (overrides config)")
    parser.add_argument("--device", default=None, help="cpu | mps | cuda | auto")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="dotted config override, repeatable (e.g. model.d_model=512)")
    parser.add_argument("--raw-dir", default=None, help="directory of *.txt documents for --build-data")
    parser.add_argument("--build-data", action="store_true", help="(re)build packed artifacts from raw text")
    parser.add_argument("--train-tokenizer", action="store_true", help="force tokenizer retraining")
    parser.add_argument("--separator", default=r"\n\s*\n", help="regex splitting a file into documents")
    parser.add_argument("--max-files", type=int, default=None, help="cap corpus files (smoke runs)")
    parser.add_argument("--resume", default=None, help="checkpoint .pt to resume from")
    parser.add_argument("--out", default=None, help="output directory (defaults to training.output_dir/<run_id>)")
    parser.add_argument("--eval-interval", type=int, default=None, help="steps between validations")
    parser.add_argument("--eval-batches", type=int, default=20, help="validation batches per eval")
    parser.add_argument("--checkpoint-interval", type=int, default=None, help="steps between checkpoints")
    parser.add_argument("--dry-run", action="store_true", help="train on random tokens; no data/tokenizer needed")
    # Precision-stage policy lives HERE, not in the library (docs/03 §14.6, plan decision 8): the
    # trainer only exposes `set_precision_stage(hard=..., temperature=...)`.
    parser.add_argument("--hard-at-step", type=int, default=None, metavar="N",
                        help="switch the precision mixture to one-hot selection at optimizer step N (Stage 4)")
    parser.add_argument("--temperature", type=float, default=None, metavar="TAU",
                        help="initial softmax temperature of the precision controller (overrides moe.precision_temperature)")
    parser.add_argument("--temperature-final", type=float, default=None, metavar="TAU",
                        help="anneal temperature linearly to this value by --hard-at-step (or by the last step)")
    return parser.parse_args(argv)


def _run_id(cfg, seed: int) -> str:
    """Build a timestamped run id from the config, variant, and seed.

    Args:
        cfg: The resolved config.
        seed: The effective run seed.

    Returns:
        A filesystem-safe run identifier.
    """
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{cfg.run_id}-{cfg.variant}-seed{seed}-{stamp}"


def _load_or_build_data(cfg, args: argparse.Namespace) -> Dict[str, object]:
    """Ensure packed artifacts exist, building them if requested or missing, then read meta.

    Args:
        cfg: The resolved config (supplies ``data.*`` paths).
        args: Parsed CLI arguments.

    Returns:
        The ``meta.json`` dictionary.

    Raises:
        FileNotFoundError: If artifacts are neither present nor buildable.
    """
    meta_file = Path(cfg.data.meta_path)
    train_bin = Path(cfg.data.train_tokens_path)
    need_build = args.build_data or not (meta_file.is_file() and train_bin.is_file())
    if need_build:
        _LOGGER.info("building dataset artifacts (raw_dir=%s)", args.raw_dir or cfg.data.raw_corpus_path)
        return build_dataset(
            cfg,
            raw_dir=args.raw_dir,
            train_tokenizer=args.train_tokenizer,
            separator=args.separator,
            max_files=args.max_files,
        )
    return read_meta(meta_file)


def _synthetic_batches(vocab: int, batch: int, seq: int) -> "object":
    """Return an infinite generator of random ``(inputs, targets)`` batches for a dry run.

    Args:
        vocab: Vocabulary upper bound for random ids.
        batch: Micro-batch size.
        seq: Sequence length.

    Returns:
        A generator yielding ``(inputs, targets)`` long tensors.
    """
    import torch

    while True:
        ids = torch.randint(1, vocab, (batch, seq), dtype=torch.long)
        yield ids[:, :-1], ids[:, 1:]


def main(argv: Optional[List[str]] = None) -> int:
    """Entry point.

    Args:
        argv: Argument list; ``None`` uses ``sys.argv``.

    Returns:
        Process exit code.
    """
    args = _parse_args(argv)

    cfg = load_config(args.config)
    if args.variant:
        cfg = apply_overrides(cfg, [f"variant={args.variant}"])
    cfg = resolve_variant(cfg)  # set the expert inventory for the selected variant (docs/04 §9.3)
    overrides: List[str] = list(args.overrides)  # user --set wins over the variant defaults
    if args.seed is not None:
        overrides.append(f"seed={args.seed}")
    if args.steps is not None:
        overrides.append(f"training.max_steps={args.steps}")
    if args.device is not None:
        overrides.append(f"training.device={args.device}")
    # The initial tau is config (it is the controller's construction argument), so it goes through
    # the override path and lands in the manifest's resolved_config; the anneal is runtime policy.
    if args.temperature is not None:
        if args.temperature <= 0:
            raise SystemExit(f"--temperature MUST be > 0, got {args.temperature}")
        overrides.append(f"moe.precision_temperature={args.temperature}")
    if args.temperature_final is not None and args.temperature_final <= 0:
        raise SystemExit(f"--temperature-final MUST be > 0, got {args.temperature_final}")
    if args.hard_at_step is not None and args.hard_at_step < 0:
        raise SystemExit(f"--hard-at-step MUST be >= 0, got {args.hard_at_step}")
    cfg = apply_overrides(cfg, overrides)

    seed = int(cfg.seed)
    seed_everything(seed)

    if args.dry_run:
        meta = {"vocab_size": cfg.model.vocab_size, "tokenizer_hash": None, "dataset_hash": None}
        _LOGGER.info("dry-run: training on random tokens (V=%d)", cfg.model.vocab_size)
    else:
        meta = _load_or_build_data(cfg, args)
        tok_vocab = int(meta["vocab_size"])
        if tok_vocab != cfg.model.vocab_size:
            _LOGGER.warning(
                "aligning model.vocab_size %d -> tokenizer vocab %d so ids stay in range",
                cfg.model.vocab_size, tok_vocab,
            )
            cfg = apply_overrides(cfg, [f"model.vocab_size={tok_vocab}"])

    run_id = _run_id(cfg, seed)
    out_dir = Path(args.out) if args.out else Path(cfg.training.output_dir) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    model = build_model(cfg)
    trainer = Trainer(cfg, model)
    trainer.model.to(trainer.device)

    start_step = 0
    if args.resume:
        start_step = trainer.resume(args.resume)
        _LOGGER.info("resumed from %s at step %d", args.resume, start_step)

    # data iterators
    if args.dry_run:
        train_batches: object = _synthetic_batches(cfg.model.vocab_size, cfg.training.micro_batch_size, cfg.training.seq_len)
        val_batches_factory = lambda: _synthetic_batches(cfg.model.vocab_size, cfg.training.micro_batch_size, cfg.training.seq_len)  # noqa: E731
    else:
        train_ds = PackedDataset(load_token_array(cfg.data.train_tokens_path), cfg.training.seq_len)
        val_ds = PackedDataset(load_token_array(cfg.data.val_tokens_path), cfg.training.seq_len)
        train_batches = train_ds.iter_batches(cfg.training.micro_batch_size, seed)
        val_batches_factory = lambda: val_ds.iter_batches(  # noqa: E731
            cfg.training.micro_batch_size, seed, shuffle=False, max_batches=args.eval_batches + 1
        )
        _LOGGER.info("dataset: %d train windows, %d val windows", train_ds.num_windows, val_ds.num_windows)

    eval_interval = args.eval_interval if args.eval_interval is not None else cfg.training.eval_interval
    ckpt_interval = args.checkpoint_interval if args.checkpoint_interval is not None else cfg.training.checkpoint_interval
    writer = JsonlMetricWriter(out_dir / "metrics.jsonl")
    state: Dict[str, object] = {"last_eval": {}}

    # Stage-4 curriculum for the precision controller (docs/03 §14.6). The horizon is the hardening
    # step when one was given, so `--temperature-final` is reached exactly as the mixture goes one-hot;
    # otherwise it is the last step. Hardening is applied ONCE, not on every step: re-asserting it is
    # harmless but reading it back as a per-step branch invites a stale-value bug.
    tau_start = float(cfg.moe.precision_temperature)
    tau_end = args.temperature_final
    hard_at = args.hard_at_step
    horizon = max(1, int(hard_at if hard_at is not None else cfg.training.max_steps))
    if hard_at is not None and hard_at >= cfg.training.max_steps:
        _LOGGER.warning(
            "--hard-at-step %d is at or beyond max_steps %d, so this run never hardens",
            hard_at, cfg.training.max_steps,
        )
    hardened = {"done": False}

    def _apply_precision_stage(step: int) -> None:
        """Move the controller along the stage ladder for this step (no-op when unconfigured)."""
        if tau_end is not None:
            fraction = min(1.0, step / horizon)
            trainer.set_precision_stage(temperature=tau_start + (tau_end - tau_start) * fraction)
        if hard_at is not None and step >= hard_at and not hardened["done"]:
            trainer.set_precision_stage(hard=True)
            hardened["done"] = True
            _LOGGER.info("precision hardened at step %d: %s", step, trainer.precision_stage()["selected"])

    def on_step(step: int, metrics: Dict[str, float]) -> None:
        """Log metrics, run scheduled validation, and checkpoint (docs/03 §11).

        Args:
            step: The current global optimizer step.
            metrics: The step's training metrics.
        """
        # BEFORE logging, so the recorded telemetry describes the stage that produced the step.
        _apply_precision_stage(step)
        writer.log({"step": step, "split": "train", **metrics})
        if eval_interval and step % eval_interval == 0:
            ev = trainer.evaluate(val_batches_factory(), max_batches=args.eval_batches)
            state["last_eval"] = ev
            writer.log({"step": step, "split": "val", **ev})
            _LOGGER.info("step %d | val_loss %.4f | val_ppl %.2f", step, ev["val_loss"], ev["val_ppl"])
            trainer.model.train()
        if ckpt_interval and step % ckpt_interval == 0:
            trainer.save_checkpoint(
                out_dir / f"step_{step:06d}.pt",
                dataset_hash=meta.get("dataset_hash"),
                tokenizer_hash=meta.get("tokenizer_hash"),
            )
            trainer.model.train()

    t0 = time.time()
    steps = trainer.train(train_batches, max_steps=cfg.training.max_steps, on_step=on_step)
    wall = time.time() - t0
    trainer.check_invariants()

    final_metrics: Dict[str, object] = dict(state["last_eval"]) or {}
    final_ckpt = trainer.save_checkpoint(
        out_dir / "final.pt", dataset_hash=meta.get("dataset_hash"), tokenizer_hash=meta.get("tokenizer_hash")
    )
    tokens_seen = steps * cfg.training.tokens_per_step
    manifest = build_manifest(
        cfg, run_id=run_id, variant=cfg.variant, seed=seed,
        dataset_hash=meta.get("dataset_hash"), tokenizer_hash=meta.get("tokenizer_hash"),
        # The learned precision decision (tau, hard, per-expert selection, both cost conventions) is
        # read off the model rather than reconstructed from config: config says what was ALLOWED, the
        # controller says what was LEARNED.
        model=trainer.model,
        final_metrics={**final_metrics, "steps": steps, "tokens_seen": tokens_seen,
                       "wall_seconds": round(wall, 2), **{f"stage_{k}": v for k, v in trainer.precision_stage().items() if k != "selected"}},
    )
    write_manifest(out_dir / "manifest.json", manifest)
    writer.close()
    _LOGGER.info(
        "done: %d steps in %.1fs | final checkpoint %s | manifest %s",
        steps, wall, final_ckpt, out_dir / "manifest.json",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
