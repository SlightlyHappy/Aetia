# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 SlightlyHappy. Aetia: https://github.com/SlightlyHappy/Aetia
# Created and maintained by SlightlyHappy. See NOTICE for the attribution terms.
"""
Model Context Protocol (MCP) server for Aetia's deterministic causal engine.

Exposes formally validated graph-theoretic causal inference tools over JSON-RPC 2.0
on stdio, so external AI agents (Claude Desktop, Cursor, Gemini CLI, automation
pipelines) can formally verify causal graphs instead of hallucinating graph math.

Run:
    python -m backend.mcp_server

Claude Desktop / MCP client config:
    {
      "mcpServers": {
        "aetia": {
          "command": "python",
          "args": ["-m", "backend.mcp_server"]
        }
      }
    }
"""

from __future__ import annotations

import json
import sys
from typing import Any, Dict, List, Optional

from . import __author__, __license__, __url__, __version__
from . import causal_core as cc
from . import dag_eval
from .causal_engine import CausalEngine

PROTOCOL_VERSION = "2024-11-05"

TOOLS: List[Dict[str, Any]] = [
    {
        "name": "identify_effect",
        "description": (
            "Compute complete causal identification for an exposure -> outcome pair on a DAG "
            "(with optional latent variables or bidirected edges): generalized adjustment criterion, "
            "all minimal adjustment sets, Henckel et al. (2022) optimal minimum-variance adjustment set, "
            "Pearl front-door sets, conditional instrument candidates, and bias-amplification (Z-bias) warnings."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "nodes": {"type": "array", "items": {"type": "string"}, "description": "All variable names."},
                "directed_edges": {
                    "type": "array",
                    "items": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 2},
                    "description": "List of [source, target] directed arrows.",
                },
                "bidirected_edges": {
                    "type": "array",
                    "items": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 2},
                    "description": "Optional [u, v] pairs sharing an unmeasured common cause.",
                },
                "latent": {"type": "array", "items": {"type": "string"}, "description": "Optional unobserved node names."},
                "exposure": {"type": "string"},
                "outcome": {"type": "string"},
                "adjusted": {"type": "array", "items": {"type": "string"}, "description": "Optional conditioning set Z to evaluate."},
                "estimand": {"type": "string", "enum": ["total_effect", "direct_effect"], "default": "total_effect"},
            },
            "required": ["nodes", "directed_edges", "exposure", "outcome"],
        },
    },
    {
        "name": "check_d_separation",
        "description": "Exact Pearlian d-separation test: is X d-separated from Y given Z in a DAG?",
        "inputSchema": {
            "type": "object",
            "properties": {
                "nodes": {"type": "array", "items": {"type": "string"}},
                "directed_edges": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}},
                "bidirected_edges": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}},
                "latent": {"type": "array", "items": {"type": "string"}},
                "x": {"type": "array", "items": {"type": "string"}},
                "y": {"type": "array", "items": {"type": "string"}},
                "z": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["nodes", "directed_edges", "x", "y"],
        },
    },
    {
        "name": "cpdag_and_implications",
        "description": (
            "Compute the Markov Equivalence Class (CPDAG via v-structures and Meek rules R1-R4) showing "
            "which edges are compelled vs reversible, plus all testable conditional independencies implied by the DAG."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "nodes": {"type": "array", "items": {"type": "string"}},
                "directed_edges": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}},
                "bidirected_edges": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}},
                "latent": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["nodes", "directed_edges"],
        },
    },
    {
        "name": "evaluate_dag_against_reference",
        "description": (
            "Evaluate a candidate DAG (e.g. an AI-drafted DAG) against an expert reference DAG using "
            "Skeleton/Oriented F1, Structural Hamming Distance (SHD), Adjustment Identification Distance "
            "(Henckel, Würtzen & Weichwald 2024), and target-effect validity."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "candidate_dagitty": {"type": "string", "description": "Candidate graph in DAGitty syntax."},
                "reference_dagitty": {"type": "string", "description": "Reference graph in DAGitty syntax."},
                "exposure": {"type": "string"},
                "outcome": {"type": "string"},
            },
            "required": ["candidate_dagitty", "reference_dagitty"],
        },
    },
]


def _cg_from_args(args: Dict[str, Any]) -> cc.CausalGraph:
    nodes = list(args.get("nodes") or [])
    directed = [(e[0], e[1]) for e in (args.get("directed_edges") or []) if len(e) == 2]
    bidirected = [(e[0], e[1]) for e in (args.get("bidirected_edges") or []) if len(e) == 2]
    latent = list(args.get("latent") or [])
    for u, v in directed + bidirected:
        if u not in nodes:
            nodes.append(u)
        if v not in nodes:
            nodes.append(v)
    return cc.build_graph(nodes, directed, bidirected, latent)


def call_tool(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    if name == "identify_effect":
        cg = _cg_from_args(args)
        if not cg.is_dag():
            return {"is_dag": False, "cycles": cg.cycles(), "error": "Graph contains directed cycle(s)."}
        x, y = str(args["exposure"]), str(args["outcome"])
        estimand = str(args.get("estimand", "total_effect"))
        z = set(args.get("adjusted") or [])
        search = cc.minimal_sets(cg, x, y, estimand=estimand)
        current_valid = (
            cc.is_single_door_set(cg, x, y, z)
            if estimand == "direct_effect"
            else cc.is_adjustment_set(cg, x, y, z)
        )
        return {
            "is_dag": True,
            "exposure": x,
            "outcome": y,
            "estimand": estimand,
            "identifiable_by_adjustment": cc.adjustment_exists(cg, x, y) if estimand == "total_effect" else bool(search.sets),
            "current_adjusted": sorted(z),
            "current_adjustment_valid": current_valid,
            "minimal_adjustment_sets": [sorted(s) for s in search.sets],
            "optimal_adjustment_set": cc.optimal_adjustment_set(cg, x, y) if estimand == "total_effect" else None,
            "frontdoor_sets": cc.frontdoor_sets(cg, x, y) if estimand == "total_effect" else [],
            "nonparametric_id": cc.identify_nonparametric(cg, x, y) if estimand == "total_effect" else None,
            "instrument_candidates": cc.instrument_candidates(cg, x, y),
            "bias_amplification_vars": cc.bias_amplification_variables(cg, x, y, z) if estimand == "total_effect" else [],
            "structural_roles": cc.structural_roles(cg, x, y),
        }

    if name == "check_d_separation":
        cg = _cg_from_args(args)
        if not cg.is_dag():
            return {"is_dag": False, "cycles": cg.cycles()}
        xs = set(args.get("x") or [])
        ys = set(args.get("y") or [])
        zs = set(args.get("z") or [])
        return {
            "is_dag": True,
            "d_separated": cc.d_separated(cg, xs, ys, zs),
            "x": sorted(xs),
            "y": sorted(ys),
            "z": sorted(zs),
        }

    if name == "cpdag_and_implications":
        cg = _cg_from_args(args)
        if not cg.is_dag():
            return {"is_dag": False, "cycles": cg.cycles()}
        return {
            "is_dag": True,
            "cpdag": cc.cpdag_edges(cg),
            "implied_independencies": cc.implied_independencies(cg),
        }

    if name == "evaluate_dag_against_reference":
        c_nodes, c_edges = CausalEngine.parse_dagitty(str(args["candidate_dagitty"]))
        r_nodes, r_edges = CausalEngine.parse_dagitty(str(args["reference_dagitty"]))
        cand = {
            "nodes": [{"id": n.id, "label": n.label, "role": n.role, "observed": n.observed} for n in c_nodes],
            "edges": [{"source": e.source, "target": e.target, "edge_type": e.edge_type} for e in c_edges],
        }
        ref = {
            "nodes": [{"id": n.id, "label": n.label, "role": n.role, "observed": n.observed} for n in r_nodes],
            "edges": [{"source": e.source, "target": e.target, "edge_type": e.edge_type} for e in r_edges],
        }
        return dag_eval.compare(
            cand,
            ref,
            exposure=args.get("exposure"),
            outcome=args.get("outcome"),
        )

    raise ValueError(f"Unknown tool: {name}")


def handle_message(msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Process one JSON-RPC 2.0 MCP message and return a response (or None for notifications)."""
    mid = msg.get("id")
    method = msg.get("method", "")
    params = msg.get("params") or {}

    if method == "notifications/initialized":
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": mid,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {
                    "name": "aetia-causal-engine",
                    "version": __version__,
                    "author": __author__,
                    "license": __license__,
                    "url": __url__,
                },
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": mid, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": mid, "result": {"tools": TOOLS}}

    if method == "tools/call":
        tname = params.get("name", "")
        targs = params.get("arguments") or {}
        try:
            payload = call_tool(tname, targs)
            return {
                "jsonrpc": "2.0",
                "id": mid,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                    "structuredContent": payload,
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": mid,
                "result": {
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                    "isError": True,
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": mid,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def serve_stdio() -> None:
    """Line-delimited JSON-RPC 2.0 MCP server loop over stdin/stdout."""
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception:
            continue
        resp = handle_message(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    serve_stdio()
