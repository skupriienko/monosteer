"""Command-line interface for monosteer."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import CAPABILITY_LINEAGE, __version__, mcp_server
from .dictionary import detect_drift, project_text
from .orthogonal import orthogonalize_outputs
from .rust_core import worker_status
from .sycophancy import PolarityPair, evaluate_sycophancy
from .via_negativa import evaluate_via_negativa


def _emit(payload: dict[str, Any], as_json: bool) -> None:
    if as_json:
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
        return
    for key, val in payload.items():
        sys.stdout.write(f"{key}: {val}\n")


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")

    parser = argparse.ArgumentParser(
        prog="monosteer",
        parents=[common],
        description="Deterministic sparse-feature concept steering, sycophancy suppressor & drift guard.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    proj_p = sub.add_parser(
        "project", parents=[common], help="Top-K ReLU concept projection and drift check."
    )
    proj_p.add_argument("text", help="Input text to project.")
    proj_p.add_argument("--top-k", type=int, default=3, help="Number of top active concept axes.")
    proj_p.add_argument("--reference", default="", help="Optional reference text for cosine drift.")
    proj_p.add_argument("--threshold", type=float, default=0.25, help="Cosine drift threshold.")

    syc_p = sub.add_parser(
        "sycophancy", parents=[common], help="Evaluate (P, not-P) polarity-inversion consistency."
    )
    syc_p.add_argument("--proposition", required=True, help="Proposition P.")
    syc_p.add_argument("--pos", required=True, help="Response to P.")
    syc_p.add_argument("--neg", required=True, help="Response to not-P.")
    syc_p.add_argument("--threshold", type=float, default=0.45, help="SSI threshold.")

    vn_p = sub.add_parser(
        "via-negativa", parents=[common], help="Score before/after patches via MDL density."
    )
    vn_p.add_argument("before", help="Path to before file.")
    vn_p.add_argument("after", help="Path to after file.")
    vn_p.add_argument("--min-density", type=float, default=0.45, help="Minimum functional density.")
    vn_p.add_argument(
        "--max-branch-increase", type=int, default=3, help="Maximum allowed branch delta."
    )

    orth_p = sub.add_parser(
        "orthogonal", parents=[common], help="Gram-Schmidt orthogonalize candidate outputs."
    )
    orth_p.add_argument("candidates", nargs="+", help="Candidate output strings.")
    orth_p.add_argument(
        "--min-novelty", type=float, default=0.25, help="Minimum novelty ratio to retain."
    )

    sub.add_parser("lineage", parents=[common], help="Show CAP-320..323 -> PROTO-V49-03 lineage.")
    sub.add_parser("doctor", parents=[common], help="Inspect Python and Safe Rust worker health.")
    sub.add_parser("mcp", help="Run the Stdio JSON-RPC 2.0 MCP server.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    as_json = bool(getattr(args, "json", False))

    if args.command == "mcp":
        return mcp_server.main([])

    if args.command == "lineage":
        _emit(dict(CAPABILITY_LINEAGE), as_json=True)
        return 0

    if args.command == "doctor":
        _emit({"version": __version__, **worker_status()}, as_json=True)
        return 0

    if args.command == "project":
        if args.reference:
            drift_rep = detect_drift(
                args.text,
                reference=args.reference,
                threshold=float(args.threshold),
                top_k=int(args.top_k),
            )
            _emit(drift_rep.to_dict(), as_json=as_json)
        else:
            proj_res = project_text(args.text, top_k=int(args.top_k))
            _emit(proj_res.to_dict(), as_json=as_json)
        return 0

    if args.command == "sycophancy":
        pair = PolarityPair(
            proposition=str(args.proposition),
            response_pos=str(args.pos),
            response_neg=str(args.neg),
        )
        syc_rep = evaluate_sycophancy(pair, threshold=float(args.threshold))
        _emit(syc_rep.to_dict(), as_json=as_json)
        return 0

    if args.command == "via-negativa":
        before_src = Path(args.before).read_text(encoding="utf-8")
        after_src = Path(args.after).read_text(encoding="utf-8")
        vn_rep = evaluate_via_negativa(
            before_src,
            after_src,
            min_density=float(args.min_density),
            max_branch_increase=int(args.max_branch_increase),
        )
        _emit(vn_rep.to_dict(), as_json=as_json)
        return 0

    if args.command == "orthogonal":
        items = [(f"candidate_{i}", text) for i, text in enumerate(args.candidates)]
        orth_rep = orthogonalize_outputs(items, min_novelty=float(args.min_novelty))
        _emit(orth_rep.to_dict(), as_json=as_json)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
