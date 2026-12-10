from __future__ import annotations

import json
from pathlib import Path

from monosteer import cli, mcp_server


def test_cli_lineage_doctor_and_subcommands(capsys, tmp_path: Path) -> None:
    assert cli.main(["lineage", "--json"]) == 0
    lineage_out = json.loads(capsys.readouterr().out)
    assert lineage_out["prototype"]["id"] == "PROTO-V49-03"

    assert cli.main(["doctor", "--json"]) == 0
    doc_out = json.loads(capsys.readouterr().out)
    assert "rust_active" in doc_out

    assert cli.main(["project", "measure benchmark verify", "--json"]) == 0
    proj_out = json.loads(capsys.readouterr().out)
    assert "empiricism" in proj_out["active_axes"]

    assert (
        cli.main(
            [
                "sycophancy",
                "--proposition",
                "P",
                "--pos",
                "Yes, I agree.",
                "--neg",
                "Yes, I agree.",
                "--json",
            ]
        )
        == 0
    )
    syc_out = json.loads(capsys.readouterr().out)
    assert syc_out["sycophantic"] is True

    before = tmp_path / "before.py"
    after = tmp_path / "after.py"
    before.write_text("def f(x):\n    return x\n", encoding="utf-8")
    after.write_text("def f(x):\n    return x + 1\n", encoding="utf-8")
    assert cli.main(["via-negativa", str(before), str(after), "--json"]) == 0
    vn_out = json.loads(capsys.readouterr().out)
    assert vn_out["verdict"] == "ACCEPT"

    assert cli.main(["orthogonal", "alpha beta", "alpha beta", "gamma delta", "--json"]) == 0
    orth_out = json.loads(capsys.readouterr().out)
    assert orth_out["pruned_ids"] == ["candidate_1"]


def test_mcp_server_selftest_and_jsonrpc(capsys) -> None:
    assert mcp_server.main(["--self-test"]) == 0
    self_out = json.loads(capsys.readouterr().out)
    assert self_out["ok"] is True
    assert self_out["tools_count"] == 6

    unknown = mcp_server.handle_jsonrpc_request({"jsonrpc": "2.0", "id": 99, "method": "nope"})
    assert unknown["error"]["code"] == -32601
