# Offline container build

The root service image requires a disposable Linux/amd64 wheelhouse supplied as the
BuildKit named context `wheelhouse`. Third-party wheels and package caches must remain
outside the repository.

Create the wheelhouse with the pinned base image so resolution matches the container's
Python and platform. `requirements-container.lock` configures PyPI and the official
PyTorch CPU index.

```powershell
$wheelhouse = Join-Path $env:TEMP "ai-body-engine-wheelhouse-$([guid]::NewGuid())"
New-Item -ItemType Directory -Path $wheelhouse | Out-Null
docker run --rm --platform linux/amd64 `
  -v "${PWD}:/input:ro" -v "${wheelhouse}:/wheelhouse" `
  python:3.12-slim@sha256:57cd7c3a7a273101a6485ba99423ee568157882804b1124b4dd04266317710de `
  python -m pip download --only-binary=:all: --dest /wheelhouse `
  --requirement /input/requirements-container.lock
```

Generate `wheelhouse.sha256` from only the downloaded `.whl` files, record the
manifest's SHA-256, and pass that value to the build. The Dockerfile verifies both the
manifest and every wheel before installing with `--no-index`.

```powershell
$manifest = Join-Path $wheelhouse "wheelhouse.sha256"
Get-ChildItem $wheelhouse -Filter *.whl | Sort-Object Name | ForEach-Object {
  "$((Get-FileHash -Algorithm SHA256 $_.FullName).Hash.ToLowerInvariant())  $($_.Name)"
} | Set-Content -Encoding ascii $manifest
$manifestHash = (Get-FileHash -Algorithm SHA256 $manifest).Hash.ToLowerInvariant()

docker build --no-cache --network=none --progress=plain `
  --build-context "wheelhouse=$wheelhouse" `
  --build-arg "WHEELHOUSE_MANIFEST_SHA256=$manifestHash" `
  --file Dockerfile --tag ai-body-engine:offline-candidate .
```

The build must show the checksum checks and dependency installation executing from
`/wheelhouse`. Any missing or modified artifact, absent manifest hash, source
distribution, or attempted package-index fallback fails the gate.
