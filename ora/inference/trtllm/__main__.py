"""Command-line capability probe for the isolated TensorRT-LLM environment."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from ora.inference.trtllm.capabilities import (
    probe_trtllm_capabilities,
    require_eviction_capability,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--require-eviction",
        action="store_true",
        help="Exit with an error until the custom ora eviction runtime is installed.",
    )
    args = parser.parse_args()

    capabilities = probe_trtllm_capabilities()
    print(json.dumps(asdict(capabilities), indent=2, sort_keys=True))
    if args.require_eviction:
        require_eviction_capability(capabilities)


if __name__ == "__main__":
    main()
