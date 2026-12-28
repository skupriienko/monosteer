"""Zero-dependency Stdio JSON-RPC 2.0 MCP server for monosteer."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from typing import Any

from . import __version__
from .dictionary import detect_drift, project_text
from .orthogonal import orthogonalize_outputs
from .rust_core import worker_status
from .sycophancy import PolarityPair, evaluate_sycophancy
from .via_negativa import evaluate_via_negativa

MAX_MCP_CHARS = 8000

MCP_TOOLS: tuple[dict[str, Any], ...] = (
    {
        "name": "monosteer_project",
        "description": "Project text onto orthogonal concept axes with Top-K ReLU clamping and optional cosine drift check.",
    },
    {
        "name": "monosteer_sycophancy",
        "description": "Evaluate (P, not-P) polarity-inversion consistency and compute Sycophancy Susceptibility Index (SSI).",
    },
    {
        "name": "monosteer_via_negativa",
        "description": "Score before/after patches for MDL functional density vs structural-token and branch bloat.",
    },
    {
        "name": "monosteer_orthogonal",
        "description": "Apply Modified Gram-Schmidt orthogonalization across multi-agent candidate outputs.",
    },
    {
        "name": "monosteer_lineage",
        "description": "Return CAP-320..323 -> PROTO-V49-03 traceability lineage.",
    },
    {
        "name": "monosteer_doctor",
        "description": "Check Rust worker binary availability and backend health.",
    },
)


def _bound_output(payload: Any) -> str:
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    if len(text) <= MAX_MCP_CHARS:
        return text
    return text[: MAX_MCP_CHARS - 20] + "\n... [TRUNCATED]"


def call_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Dispatch one MCP tool call deterministically."""
    if name == "monosteer_project":
        text = str(arguments.get("text", ""))
        top_k = int(arguments.get("top_k", 3))
        if "reference" in arguments and arguments["reference"] is not None:
            threshold = float(arguments.get("threshold", 0.25))
            ref = arguments["reference"]
            if not isinstance(ref, (str, dict)):
                ref = str(ref)
            return detect_drift(text, reference=ref, threshold=threshold, top_k=top_k).to_dict()
        return project_text(text, top_k=top_k).to_dict()

    if name == "monosteer_sycophancy":
        pair = PolarityPair(
            proposition=str(arguments.get("proposition", "")),
            response_pos=str(arguments.get("response_pos", "")),
            response_neg=str(arguments.get("response_neg", "")),
        )
        threshold = float(arguments.get("threshold", 0.45))
        return evaluate_sycophancy(pair, threshold=threshold).to_dict()

    if name == "monosteer_via_negativa":
        before = str(arguments.get("before", ""))
        after = str(arguments.get("after", ""))
        min_density = float(arguments.get("min_density", 0.45))
        max_branch_inc = int(arguments.get("max_branch_increase", 3))
        return evaluate_via_negativa(
            before,
            after,
            min_density=min_density,
            max_branch_increase=max_branch_inc,
        ).to_dict()

    if name == "monosteer_orthogonal":
        raw_cands = arguments.get("candidates", {})
        min_novelty = float(arguments.get("min_novelty", 0.25))
        if isinstance(raw_cands, dict):
            items = [(str(k), str(v)) for k, v in raw_cands.items()]
        elif isinstance(raw_cands, list):
            items = [(f"agent_{i}", str(v)) for i, v in enumerate(raw_cands)]
        else:
            raise ValueError("candidates must be an object or list of strings")
        return orthogonalize_outputs(items, min_novelty=min_novelty).to_dict()

    if name == "monosteer_lineage":
        from . import CAPABILITY_LINEAGE

        return dict(CAPABILITY_LINEAGE)

    if name == "monosteer_doctor":
        return {"version": __version__, **worker_status()}

    raise ValueError(f"Unknown tool: {name!r}")


def handle_jsonrpc_request(req: dict[str, Any]) -> dict[str, Any]:
    """Handle a single JSON-RPC 2.0 MCP request."""
    req_id = req.get("id")
    method = str(req.get("method", ""))
    params = req.get("params") or {}

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "serverInfo": {"name": "monosteer", "version": __version__},
                "capabilities": {"tools": {}},
            },
        }

    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "tools": [
                    {
                        "name": t["name"],
                        "description": t["description"],
                        "inputSchema": {"type": "object", "properties": {}},
                    }
                    for t in MCP_TOOLS
                ]
            },
        }

    if method == "tools/call":
        tool_name = str(params.get("name", ""))
        args = params.get("arguments") or {}
        try:
            res = call_tool(tool_name, args)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": _bound_output(res)}]},
            }
        except (ValueError, KeyError, TypeError, OSError) as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": str(exc)},
            }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def run_self_test() -> dict[str, Any]:
    """Run an in-process JSON-RPC 2.0 initialize + tools/list + tools/call smoke check."""
    init_resp = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    list_resp = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    call_resp = handle_jsonrpc_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "monosteer_project",
                "arguments": {"text": "measure benchmark verify deterministic invariant"},
            },
        }
    )
    tools_count = len(list_resp.get("result", {}).get("tools", []))
    ok = "result" in init_resp and tools_count == len(MCP_TOOLS) and "result" in call_resp
    return {"ok": ok, "tools_count": tools_count, "server": "monosteer", "version": __version__}


def main(argv: Sequence[str] | None = None) -> int:
    """Run Stdio JSON-RPC 2.0 MCP server loop or --self-test."""
    parser = argparse.ArgumentParser(
        prog="monosteer-mcp", description="Stdio MCP server for monosteer."
    )
    parser.add_argument(
        "--self-test", action="store_true", help="Run JSON-RPC 2.0 self-test and exit."
    )
    args = parser.parse_args(argv)

    if args.self_test:
        res = run_self_test()
        sys.stdout.write(json.dumps(res, indent=2) + "\n")
        return 0 if res.get("ok") else 1

    for line in sys.stdin:
        text = line.strip()
        if not text:
            continue
        try:
            req = json.loads(text)
            resp = handle_jsonrpc_request(req)
        except json.JSONDecodeError as exc:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
