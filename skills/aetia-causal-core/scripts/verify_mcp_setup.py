# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 SlightlyHappy. Aetia: https://github.com/SlightlyHappy/Aetia
"""
Verify Aetia MCP server installation and run a deterministic self-test
(Napkin graph Shpitser-Pearl ID + Optimal O(X,Y) check) over JSON-RPC 2.0.

Usage:
    python scripts/verify_mcp_setup.py
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path


def _find_mcp_command() -> list[str] | None:
    if shutil.which("aetia-mcp"):
        return ["aetia-mcp"]
    try:
        if importlib.util.find_spec("backend.mcp_server") is not None:
            return [sys.executable, "-m", "backend.mcp_server"]
    except ModuleNotFoundError:
        pass
    # Also check parent repo layout when executed directly from skills/aetia-causal-core/scripts/
    repo_root = Path(__file__).resolve().parents[3]
    if (repo_root / "backend" / "mcp_server.py").exists():
        return [sys.executable, "-m", "backend.mcp_server"]
    return None


def main() -> int:
    cmd = _find_mcp_command()
    if cmd is None:
        print(
            json.dumps(
                {
                    "status": "not_installed",
                    "install_command": "pip install git+https://github.com/SlightlyHappy/Aetia.git",
                    "note": "Install Aetia locally, then add aetia-mcp to your MCP client config (see assets/mcp-config-snippets.json).",
                },
                indent=2,
            )
        )
        return 1

    repo_root = Path(__file__).resolve().parents[3]
    cwd = str(repo_root) if (repo_root / "backend" / "mcp_server.py").exists() else None

    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "identify_effect",
                "arguments": {
                    "nodes": ["W", "Z", "X", "Y"],
                    "directed_edges": [["W", "Z"], ["Z", "X"], ["X", "Y"]],
                    "bidirected_edges": [["W", "X"], ["W", "Y"]],
                    "exposure": "X",
                    "outcome": "Y",
                },
            },
        },
    ]

    proc = subprocess.run(
        cmd,
        input="\n".join(json.dumps(r) for r in requests) + "\n",
        text=True,
        capture_output=True,
        cwd=cwd,
        timeout=30,
    )
    if proc.returncode != 0:
        print(json.dumps({"status": "error", "returncode": proc.returncode, "stderr": proc.stderr}, indent=2))
        return 1

    responses = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    server_info = responses[0]["result"]["serverInfo"]
    tools = [t["name"] for t in responses[1]["result"]["tools"]]
    napkin = responses[2]["result"]["structuredContent"]

    assert napkin["nonparametric_id"]["identifiable"] is True, "Napkin graph should be identifiable via Shpitser-Pearl ID"
    assert napkin["nonparametric_id"]["method"] == "general_id_do_calculus"

    print(
        json.dumps(
            {
                "status": "ok",
                "command": cmd,
                "server": server_info,
                "tools": tools,
                "self_test_napkin_id": napkin["nonparametric_id"]["method"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
