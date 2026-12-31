#!/usr/bin/env python
"""Render a Group 1D (macro-topology) batch on CPU and write a provenance manifest.

Group 1D = autograph macro-topologies from ``hw_score_sim.macro_topologies``:
``debussy_rastrum`` (blank rastrum staves inside systems), ``quartet_zero_gap`` (continuous
pre-ruled quartet paper with faint braces) and ``mozart_deleted_bar`` (mid-system crossed-out
bars omitted from the ground truth). Optionally writes the exact binary ink occupancy mask.

Example (CPU only, local 4080S supervisor consumes the output dir)::

    set CUDA_VISIBLE_DEVICES=-1
    python scripts/build_group1d_batch.py --inputs D:/scores/xml_dir --out-dir D:/tmp/group1d_wave \
        --pages 300 --seed 20261231 --ink-occupancy-mask --export-train

Every page is ``(seed + i)``-deterministic; topology is sampled per page from
``macro_topologies.DECLARED_DISTRIBUTIONS``. Per-row provenance (topology, realised parameters,
deleted-bar slots with GT omission, GT measure ranges per system) is written to
``group1d_manifest.jsonl``. Rows carry NO training labels of their own: bekern/layer_mask/license
fields are added by the downstream wave builder from ``gt_systems`` + the source score.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

from hw_score_sim import macro_topologies, styles
from hw_score_sim.renderer import render_score_handwritten

SCORE_SUFFIXES = (".musicxml", ".xml", ".mxl", ".mscx", ".mscz")


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", type=Path, required=True, help="Score file or directory of scores")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--pages", type=int, default=24)
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--topology", default="auto", choices=["auto", *macro_topologies.TOPOLOGIES])
    ap.add_argument("--styles", default="", help="Comma list of style names (default: all registered, cycled)")
    ap.add_argument("--page-w", type=int, default=1650)
    ap.add_argument("--page-h", type=int, default=2200)
    ap.add_argument("--substrate-mode", default="clean_for_degrade", choices=["standalone", "clean_for_degrade"])
    ap.add_argument("--ink-occupancy-mask", action="store_true")
    ap.add_argument("--export-train", action="store_true", help="Also export per-system crops + MusicXML/beKern (needs assembly-serialize)")
    args = ap.parse_args(argv)

    files = [args.inputs] if args.inputs.is_file() else sorted(
        p for p in args.inputs.rglob("*") if p.suffix.lower() in SCORE_SUFFIXES
    )
    if not files:
        print(f"no scores under {args.inputs}", file=sys.stderr)
        return 1
    style_names = [s.strip() for s in args.styles.split(",") if s.strip()] or list(styles.list_styles())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.out_dir / "group1d_manifest.jsonl"
    n_ok = n_fail = 0
    with manifest.open("w", encoding="utf-8") as fh:
        for i in range(args.pages):
            seed = int(args.seed) + i
            score_path = files[i % len(files)]
            style_name = style_names[i % len(style_names)]
            stem = f"g1d_{i:05d}"
            out_png = args.out_dir / f"{stem}.png"
            try:
                gt = render_score_handwritten(
                    score_path,
                    style_name,
                    out_png,
                    seed=seed,
                    page_w=args.page_w,
                    page_h=args.page_h,
                    substrate_mode=args.substrate_mode,
                    group1d_topology=args.topology,
                    return_ink_occupancy_mask=args.ink_occupancy_mask,
                    export_train_dir=(args.out_dir / "train" / stem) if args.export_train else None,
                )
            except Exception as exc:  # keep the wave going; failures are logged, never silently dropped
                n_fail += 1
                fh.write(json.dumps({"stem": stem, "seed": seed, "source": str(score_path), "style": style_name, "error": repr(exc)[:300]}) + "\n")
                continue
            n_ok += 1
            row = {
                "stem": stem,
                "image": str(out_png),
                "gt_json": str(out_png.with_suffix(".json")),
                "seed": seed,
                "source": str(score_path),
                "style": style_name,
                "generator": f"hw-score-sim+{macro_topologies.GROUP1D_VERSION}",
                "group1d": gt.get("group1d"),
                "group1d_realised": gt.get("group1d_realised"),
                "ink_occupancy_mask": (gt.get("ink_occupancy_mask") or {}).get("path"),
                "gt_systems": [
                    {
                        "system_index": s["system_index"],
                        "gt_measure_start": s["gt_measure_start"],
                        "gt_measure_end": s["gt_measure_end"],
                        "part_indices": s["part_indices"],
                    }
                    for s in gt["systems"]
                    if not s["is_blank_prerule"]
                ],
            }
            fh.write(json.dumps(row) + "\n")
    print(f"[group1d] ok={n_ok} fail={n_fail} manifest={manifest}")
    return 0 if n_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
