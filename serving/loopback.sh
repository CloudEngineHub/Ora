#!/usr/bin/env bash
# Native worker libraries (PyTorch, ZMQ and MPI) open TCP sockets independently of the HTTP/WS host.
# Preload the loopback guard in the model process tree, including spawned workers.
enable_loopback() {
  local source cache shared temp
  source=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/loopback.c
  cache=${ONE_MODEL_ROOT:-$(dirname "$(dirname "$source")")}/.cache/loopback
  mkdir -p "$cache"
  shared=$cache/$(sha256sum "$source" | cut -c1-24).so
  if [ ! -f "$shared" ]; then
    temp=$(mktemp "$cache/build.XXXXXXXX")
    if ! gcc -O2 -Wall -shared -fPIC "$source" -ldl -o "$temp"; then rm -f "$temp"; return 1; fi
    mv -f "$temp" "$shared"
  fi
  export LD_PRELOAD="$shared${LD_PRELOAD:+:$LD_PRELOAD}"
}
