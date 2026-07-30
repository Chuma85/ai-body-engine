from __future__ import annotations

import argparse
import json
from pathlib import Path

from .manifest import ReleaseManifest
from .packaging import (
    AcceptancePolicy,
    generate_acceptance_evidence_bundle,
    reproduce_fixture_inference,
    validate_candidate,
    verify_artifact_hashes,
    write_bundle,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build candidate-only AI Body Engine release evidence."
    )
    parser.add_argument("manifest")
    parser.add_argument("--current")
    parser.add_argument("--policy", required=True)
    parser.add_argument("--model-artifact")
    parser.add_argument("--dependency-lock")
    parser.add_argument("--inference-config")
    parser.add_argument("--rollback-artifact")
    parser.add_argument("--fixture")
    parser.add_argument("--fixture-output")
    parser.add_argument("--bundle-output")
    args = parser.parse_args()
    candidate = ReleaseManifest.load(args.manifest)
    current = ReleaseManifest.load(args.current) if args.current else None
    policy = AcceptancePolicy(
        **json.loads(Path(args.policy).read_text(encoding="utf-8"))
    )
    validation = validate_candidate(candidate, policy, current)
    artifact_paths = {
        "modelArtifact": args.model_artifact,
        "dependencyLock": args.dependency_lock,
        "inferenceConfiguration": args.inference_config,
        "rollbackArtifact": args.rollback_artifact,
    }
    artifacts = (
        verify_artifact_hashes(candidate, artifact_paths)
        if all(artifact_paths.values())
        else {}
    )
    reproduction = {}
    if args.fixture and args.fixture_output:
        fixture = json.loads(Path(args.fixture).read_text(encoding="utf-8"))
        output = json.loads(Path(args.fixture_output).read_text(encoding="utf-8"))
        reproduction = reproduce_fixture_inference(candidate, fixture, lambda _: output)
    bundle = generate_acceptance_evidence_bundle(
        candidate, validation, artifacts, reproduction
    )
    if args.bundle_output:
        write_bundle(bundle, args.bundle_output)
    print(json.dumps(bundle, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
