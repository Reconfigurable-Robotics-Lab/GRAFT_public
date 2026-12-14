"""Upload the provided mode-specific records to the user's own vector store."""

import argparse
from contextlib import ExitStack
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=["prehensile", "nonprehensile"])
    parser.add_argument("--dry-run", action="store_true", help="List the local record count without accessing the API.")
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent.parent / "data" / "experience" / args.mode
    files = sorted(folder.glob("*.txt"))
    expected = 30 if args.mode == "prehensile" else 32
    if len(files) != expected:
        parser.error(f"Expected {expected} dictionary records; found {len(files)}")
    print(f"{args.mode}: {len(files)} confirmed-success records")
    if args.dry_run:
        return
    if not os.environ.get("OPENAI_API_KEY"):
        parser.error("Set OPENAI_API_KEY before uploading")
    from openai import OpenAI

    client = OpenAI()
    store = client.vector_stores.create(name=f"GRAFT-{args.mode}")
    print(f"Created vector store: {store.id}", flush=True)
    with ExitStack() as stack:
        streams = [stack.enter_context(path.open("rb")) for path in files]
        batch = client.vector_stores.file_batches.upload_and_poll(vector_store_id=store.id, files=streams)
    if batch.status != "completed":
        raise RuntimeError(f"Vector-store ingestion did not complete: {batch.status}; counts={batch.file_counts}")
    print(f"Use --vector-store-id {store.id} with the GRAFT experiment command")


if __name__ == "__main__":
    main()
