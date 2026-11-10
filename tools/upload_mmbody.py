"""Upload the verified WiCompass mmBody archive over OpenSSH with resume."""

import argparse
import hashlib
import shlex
import subprocess
import sys
import time
from pathlib import Path


ARCHIVE_NAME = "mmbody.tar.gz"
ARCHIVE_SIZE = 19_583_117_178
ARCHIVE_MD5 = "ee6f0e06e9e0dba35b4dd9077ad5aae1"
SERVER_DIR = "/mnt/data/lzy/workspace/mesh_gen"
CHUNK_SIZE = 100 * 1024 * 1024

RECEIVER = r"""
import fcntl
import hashlib
import os
import select
import shutil
import sys
from pathlib import Path


def checksum(path):
    digest = hashlib.md5()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def receive(destination, size, expected_md5, chunk_size):
    state = destination.parent / "dataset_mmbody_upload"
    state.mkdir(exist_ok=True)
    partial = state / (destination.name + ".part")
    with (state / "upload.lock").open("ab") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise OSError("Another mmBody upload is already running.") from None

        if destination.exists():
            if destination.stat().st_size != size or checksum(destination) != expected_md5:
                raise OSError(f"Destination exists with different content: {destination}")
            print("DONE", flush=True)
            return

        with partial.open("ab", buffering=chunk_size) as output:
            offset = output.tell()
            if offset > size:
                raise OSError(f"Partial upload is too large: {partial}")
            remaining = size - offset
            if remaining > shutil.disk_usage(destination.parent).free:
                raise OSError(f"Not enough server disk space for {remaining:,} remaining bytes.")
            print(f"READY {offset} {checksum(partial)}", flush=True)
            incoming = sys.stdin.fileno()
            timeout = 600 if offset else 120  # Allow time for the client to verify a large prefix.
            while remaining:
                readable, _, _ = select.select([incoming], [], [], timeout)
                if not readable:
                    raise OSError(f"No upload data received for {timeout} seconds. Partial file kept at {partial}")
                block = os.read(incoming, min(1024 * 1024, remaining))
                if not block:
                    raise OSError(f"Upload interrupted. Partial file kept at {partial}")
                output.write(block)
                remaining -= len(block)
                timeout = 120
            output.flush()
            os.fsync(output.fileno())

        if partial.stat().st_size != size or checksum(partial) != expected_md5:
            raise OSError(f"Checksum mismatch. Move {partial} aside before starting again.")
        os.link(partial, destination)
        partial.unlink()
        print("DONE", flush=True)


try:
    receive(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
except OSError as exc:
    sys.exit(str(exc))
"""


def upload(source, host, port):
    target = f"{SERVER_DIR}/{ARCHIVE_NAME}"
    remote = shlex.join([
        "python3", "-u", "-c", RECEIVER, target, str(ARCHIVE_SIZE), ARCHIVE_MD5, str(CHUNK_SIZE),
    ])
    command = [
        "ssh", "-T", "-p", str(port), "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
        "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3", "--", host, remote,
    ]

    with source.open("rb") as archive:
        if source.stat().st_size != ARCHIVE_SIZE:
            raise OSError(f"Expected {ARCHIVE_SIZE:,} bytes in {source}.")
        print(f"Connecting to {host} and checking existing upload data...", flush=True)
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as ssh:
            try:
                reply = ssh.stdout.readline().decode().split()
                if reply == ["DONE"]:
                    if ssh.wait() != 0:
                        raise OSError("SSH exited with an error.")
                    print(f"Verified archive already exists at {target}")
                    return
                if len(reply) != 3 or reply[0] != "READY":
                    raise OSError("Server did not start the upload. Check the SSH output above.")
                offset = int(reply[1])
                if not 0 <= offset <= ARCHIVE_SIZE:
                    raise OSError(f"Invalid resume offset from server: {offset}")

                if offset:
                    print(f"Checking {offset / 1e9:.2f} GB already on the server...", flush=True)
                digest = hashlib.md5()
                while archive.tell() < offset:
                    block = archive.read(min(CHUNK_SIZE, offset - archive.tell()))
                    if not block:
                        raise OSError("Local archive ended before the resume offset.")
                    digest.update(block)
                if digest.hexdigest() != reply[2]:
                    raise OSError("Partial upload differs from the local archive. Move "
                                  f"{SERVER_DIR}/dataset_mmbody_upload/{ARCHIVE_NAME}.part aside first.")

                last_report = 0.0
                remaining = ARCHIVE_SIZE - offset
                while remaining:
                    block = archive.read(min(CHUNK_SIZE, remaining))
                    if not block:
                        raise OSError("Local archive ended before all bytes were sent.")
                    ssh.stdin.write(block)
                    remaining -= len(block)
                    now = time.monotonic()
                    if now - last_report >= 1:
                        sent = archive.tell()
                        print(f"\r{sent / 1e9:.2f} / {ARCHIVE_SIZE / 1e9:.2f} GB "
                              f"({sent / ARCHIVE_SIZE:.1%})", end="", flush=True)
                        last_report = now
                ssh.stdin.close()
                print("\nChecking the full archive MD5 on the server...", flush=True)
                done = ssh.stdout.readline().strip() == b"DONE"
                if ssh.wait() != 0 or not done:
                    raise OSError("Upload did not finish. Check the SSH output above.")
            finally:
                if ssh.poll() is None:
                    ssh.terminate()

    print(f"Uploaded and verified: {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", help="SSH destination, such as user@server")
    parser.add_argument("--port", type=int, default=22022)
    parser.add_argument("--source", type=Path, default=Path.home() / "Downloads" / ARCHIVE_NAME)
    args = parser.parse_args()
    try:
        upload(args.source, args.host, args.port)
    except (OSError, ValueError) as exc:
        print(f"\n{exc}\nRerun the same command to resume once the issue is resolved.", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped. Rerun the same command to resume.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
