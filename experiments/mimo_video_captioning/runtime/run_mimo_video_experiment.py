"""Native MiMo fixed130: isolated Docker run with a mandatory live preflight."""

import argparse
import asyncio
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace

from gateway_client import MODEL, GatewayClient
from video_caption_metrics import CaptionLedger
from video_captioning import CaptioningAdapter, load_prepared_captions
from model_tokenization import load_token_counter
from openrouter_baseline import API_BASE as JUDGE_BASE, JUDGE, ROOT, atomic_json
from run_caption_experiment import FIXED_SHA256, REVISION
from run_video_benchmark import preflight, run, validate_web_tools


def load_credentials(path: Path, names: set[str], optional: set[str] = frozenset()):
    """Only load the named services; never serialize credential values."""

    for line in path.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        name, value = line.split("=", 1)
        name = name.strip()
        if name in names or name in optional:
            os.environ[name] = value.strip().strip("\"'")

    missing = sorted(name for name in names if not os.environ.get(name))
    if missing:
        raise ValueError("Missing credentials: " + ", ".join(missing))


def usage_by_service(path: Path) -> dict:

    totals = {}
    if not path.exists():
        return totals
    for line in path.read_text().splitlines():
        record = json.loads(line)
        service = "openrouter_judge" if record["judge"] else "gateway_agent"
        row = totals.setdefault(service, {
            "requests": 0, "input_tokens": 0, "output_tokens": 0,
            "requests_without_usage": 0, "reported_cost_usd": 0.0,
            "requests_without_cost": 0,
            "local_estimates": {"input_text_tokens": 0, "tool_schema_tokens": 0, "output_text_tokens": 0},
        })
        usage = record.get("usage", {})
        row["requests"] += 1
        row["input_tokens"] += usage.get("prompt_tokens", 0) or 0
        row["output_tokens"] += usage.get("completion_tokens", 0) or 0
        row["requests_without_usage"] += not bool(usage)
        row["requests_without_cost"] += usage.get("cost") is None
        row["reported_cost_usd"] += usage.get("cost", 0) or 0
        local = record.get("local_token_estimate", {})
        row["local_estimates"]["input_text_tokens"] += local.get("input", {}).get("text_tokens", 0)
        row["local_estimates"]["tool_schema_tokens"] += local.get("input", {}).get("tool_schema_tokens", 0)
        row["local_estimates"]["output_text_tokens"] += local.get("output", {}).get("text_tokens", 0)

    return totals


async def main():

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--services-env", type=Path, default=Path("/run/secrets/services.env"))
    parser.add_argument("--gateway-env", type=Path, default=Path("/run/secrets/gateway.env"))
    parser.add_argument("--run-dir", type=Path, default=ROOT / "outputs/mimo_caprl_video_fixed130")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--caption-inputs", type=Path,
                        help="Frozen CapRL captions counted with the MiMo tokenizer and image processor")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--jina-reader-mode", choices=("authenticated", "anonymous"), default="authenticated")
    parser.add_argument("--allow-jina-mode-change", action="store_true")
    args = parser.parse_args()
    if args.concurrency != 4 or args.caption_inputs is None:
        parser.error("This experiment requires frozen captions and concurrency=4")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    lock = (args.run_dir / "experiment.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def status(phase, **fields):
        atomic_json(args.run_dir / "experiment.json", {
            "phase": phase, "pid": os.getpid(),
            "updated_at": datetime.now(timezone.utc).isoformat(), **fields,
        })

    client = None
    try:
        status("preparing")
        os.environ["JINA_READER_MODE"] = args.jina_reader_mode
        service_keys = {"OPENROUTER_API_KEY", "SERPER_API_KEY"}
        optional_keys = set()
        if args.jina_reader_mode == "authenticated":
            service_keys.add("JINA_API_KEY")
            optional_keys.add("JINA_API_KEY_2")
        load_credentials(
            args.services_env,
            service_keys,
            optional=optional_keys,
        )
        load_credentials(args.gateway_env, {"E_TOKEN", "E_API_BASE"}, optional={"E_POOL"})
        token = os.environ["E_TOKEN"]
        pool = os.environ.get("E_POOL", "")
        dataset = ROOT / "data/omnigaia_fixed130/metadata.json"
        if hashlib.sha256(dataset.read_bytes()).hexdigest() != FIXED_SHA256:
            raise ValueError("Fixed130 dataset changed")
        items = json.loads(dataset.read_text())
        if len(items) != 130:
            raise ValueError("Expected exactly 130 tasks")
        prepared_captions = (
            load_prepared_captions(args.caption_inputs, args.model, FIXED_SHA256)
            if args.caption_inputs else None
        )

        status("preparing_tokenizer", model=args.model)
        counter = await load_token_counter(args.model, Path("/app/pinned_tokenizer_cache"))
        if prepared_captions is not None:
            for row in [*prepared_captions["records"].values(), *prepared_captions["video_records"].values()]:
                if counter.count_text(row["caption_block"]) != row["caption_tokens_single"]:
                    raise ValueError("Prepared caption count differs from the runtime MiMo tokenizer")
        atomic_json(args.run_dir / "tokenizer.json", counter.provenance)
        client = GatewayClient(
            token, pool, os.environ["OPENROUTER_API_KEY"], args.run_dir / "preflight/requests.jsonl",
            api_base=os.environ.get("MODEL_API_BASE", os.environ["E_API_BASE"]),
            model=args.model, token_counter=counter,
        )
        source_commit = (ROOT / "source_commit.txt").read_text().strip()
        config = SimpleNamespace(
            run_dir=args.run_dir / "preflight", model=args.model, judge=JUDGE,
            dataset_revision=REVISION, input_file=dataset, concurrency=args.concurrency, caption_inputs=args.caption_inputs,
            max_turns=50, max_tokens=20480, item_timeout=36000,
            image_mode="image_captioning" if prepared_captions is not None else "native",
        )
        status("preflight")
        response = await client.http.get(client.api_base + "/models", headers=client.headers())
        response.raise_for_status()
        models = {row["id"]: row for row in response.json()["data"]}
        if args.model not in models:
            raise RuntimeError("The selected model is absent from the API catalog")
        response = await client.judge.http.get(JUDGE_BASE + "/models")
        response.raise_for_status()
        judges = {row["id"]: row for row in response.json()["data"]}
        models[JUDGE] = judges[JUDGE]

        # Access failures must stop before any benchmark tasks are submitted.
        await validate_web_tools(client)
        probe_items = [next(item for item in items if item["id"] == item_id) for item_id in [8, 1]]
        adapter = None
        if prepared_captions is not None:
            client.caption_ledger = CaptionLedger(config.run_dir)
            adapter = CaptioningAdapter(config.run_dir, client.caption_ledger, prepared_captions)
        try:
            await preflight(config, client, probe_items, models, caption_adapter=adapter)
        finally:
            if adapter is not None:
                await adapter.close()
                client.caption_ledger = None
        if args.preflight_only:
            status("preflight_passed")
            return

        config.run_dir = args.run_dir
        client.request_log = args.run_dir / "requests.jsonl"
        client.judge.request_log = client.request_log
        status("running")
        await run(config, client, items, models, backend="gateway", source_commit=source_commit,
                  tokenizer_provenance=counter.provenance, prepared_captions=prepared_captions,
                  allow_jina_mode_change=args.allow_jina_mode_change)
        status("completed")
    except Exception as exc:
        detail = client.redact(str(exc)) if client else str(exc)
        status("stopped", error_type=type(exc).__name__, error=detail)
        raise SystemExit(detail) from None
    finally:
        if client:
            await client.close()
        atomic_json(args.run_dir / "usage_by_service.json", {
            "benchmark": usage_by_service(args.run_dir / "requests.jsonl"),
            "preflight": usage_by_service(args.run_dir / "preflight/requests.jsonl"),
            "note": "Only returned usage is counted. Missing cost means unknown, not free.",
        })


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    asyncio.run(main())
