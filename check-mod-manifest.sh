#!/bin/bash
# Checks that linuxserver.io's mod loader can read a published image: ./check-mod-manifest.sh ghcr.io/owner/repo:tag
#
# The loader (/docker-mods in every lsio container) offers only the two Accept types below. For
# a bare OCI image manifest ghcr answers that with a 404, and the loader then skips the mod and
# starts the container without it, so nothing fails where anyone would see it.
set -euo pipefail

REF="${1:?usage: check-mod-manifest.sh registry/owner/repo:tag}"
REGISTRY="${REF%%/*}"
REPO="${REF#*/}"
TAG="${REPO##*:}"
REPO="${REPO%:*}"

# Anonymous, as the loader is: an image only its owner can pull is just as broken for users.
TOKEN=$(curl -fsS --retry 5 --max-time 30 \
    "https://$REGISTRY/token?scope=repository:$REPO:pull" | jq -r '.token')

# No -f: the registry's error body says what is wrong, and curl would discard it.
MANIFEST=$(curl -sS --retry 5 --max-time 30 \
    --header "Accept: application/vnd.docker.distribution.manifest.v2+json" \
    --header "Accept: application/vnd.oci.image.index.v1+json" \
    --header "Authorization: Bearer $TOKEN" \
    "https://$REGISTRY/v2/$REPO/manifests/$TAG")

# One layer exactly: the loader downloads .layers[0] and ignores the rest. It can also follow
# an index, which this rejects, because the workflow only ever publishes a plain manifest.
LAYERS=$(jq -r '.layers // [] | length' <<< "$MANIFEST")
if [ "$LAYERS" != 1 ]; then
    echo "ERROR: the lsio mod loader cannot install $REF: expected 1 layer, got $LAYERS"
    echo "$MANIFEST"
    exit 1
fi
echo "OK: the lsio mod loader can read $REF"
