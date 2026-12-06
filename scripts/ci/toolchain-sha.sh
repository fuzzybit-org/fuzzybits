#!/usr/bin/env bash
# Content address of the CI toolchain image (`<ACPP_REF>-generic-<sha12>`):
# the pins and the Dockerfile that consumes them. Hashing toolchain.env alone
# let a Dockerfile-only change overwrite an "immutable" tag in place.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# scripts/dev/ws.sh runs this on developer machines too; macOS has shasum, and older releases lack sha256sum.
if command -v sha256sum >/dev/null 2>&1; then
  digest=(sha256sum)
else
  digest=(shasum -a 256)
fi
cat "${root}/toolchain.env" "${root}/docker/toolchain.Dockerfile" | "${digest[@]}" | cut -c1-12
