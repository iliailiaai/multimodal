"""Forward encrypted Gateway traffic from IPv4-only Colima through macOS IPv6."""

import argparse
import asyncio
import contextlib
import json
import time

from launch import CONTEXT


async def copy_stream(reader, writer):

    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    finally:
        writer.close()


async def forward(client_reader, client_writer, upstream_host):

    try:
        upstream_reader, upstream_writer = await asyncio.wait_for(
            asyncio.open_connection(upstream_host, 443), timeout=20,
        )
        # No TLS termination: the container still verifies Gateway's certificate.
        await asyncio.gather(
            copy_stream(client_reader, upstream_writer),
            copy_stream(upstream_reader, client_writer),
        )
    except (OSError, asyncio.TimeoutError):
        client_writer.close()


async def main():

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--container", required=True)
    parser.add_argument("--upstream-host", required=True)
    args = parser.parse_args()
    async def handle(reader, writer):
        await forward(reader, writer, args.upstream_host)

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    print(json.dumps({"port": server.sockets[0].getsockname()[1]}), flush=True)
    deadline = time.monotonic() + 60
    observed_running = False

    async with server:
        while True:
            process = await asyncio.create_subprocess_exec(
                "docker", "--context", CONTEXT, "inspect", args.container,
                "--format", "{{.State.Running}}",
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
            )
            output, _ = await process.communicate()
            running = output.strip() == b"true"
            if running:
                observed_running = True
            elif process.returncode == 0 or observed_running or time.monotonic() >= deadline:
                return
            await asyncio.sleep(5)


if __name__ == "__main__":
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(main())
