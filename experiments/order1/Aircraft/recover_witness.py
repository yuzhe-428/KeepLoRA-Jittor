"""Restore the Aircraft active-adapter score witness after a completed last checkpoint."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

from train_stage import HERE, PREVIOUS, Stage, chunks, sha
from full_pair import check_source, read, validate_tokens, verify_orders


def verify_scores(path, rows, classes):
    with np.load(path, allow_pickle=False) as record:
        if not np.array_equal(record["rows"], rows):
            raise ValueError(f"Unexpected witness rows in {path}")
        scores = record["scores"]
        if scores.shape != (len(rows), classes) or not np.isfinite(scores).all():
            raise ValueError(f"Incomplete witness scores in {path}")
        return scores


def install_if_missing(path, arrays):
    # The native training witness takes precedence if it appears during recovery.
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        try:
            os.link(temporary, path)
        except FileExistsError:
            return False
        return True
    finally:
        temporary.unlink(missing_ok=True)


def load_stage(a, manifest, names):
    weights = a.project / "data" / "clip_weights.npz"
    kernel = HERE.parent / "计图训练内核"
    models = a.project / "experiments" / "multilayer"
    sources = [weights, kernel / "official_init.py", HERE / "train_stage.py", models / "jittor_towers.py",
               a.project / "jittor_model.py", a.project / "frozen_clip.py"]
    for source in sources:
        if sha(source) != manifest["sha256"][source.name]:
            raise ValueError(f"Model or code fingerprint mismatch: {source}")
    verify_orders(a, manifest)
    ids = validate_tokens(a, manifest, names)
    sys.path[:0] = [str(models), str(a.project), str(kernel)]
    cfg = argparse.Namespace(out=a.stage, data=a.data, weights=weights, device=manifest["device"],
                             first=manifest["first"], seed=manifest["seed"], text_chunk=manifest["text_chunk"],
                             micro=manifest["micro"], batch=manifest["batch"], epochs=manifest["epochs"])
    train = list(zip(manifest["image_ids_train"], manifest["train_targets"]))
    test = list(zip(manifest["image_ids_test"], manifest["test_targets"]))
    return Stage(cfg, (train, test, ids, {}))


def restored_scores(stage, rows, steps):
    base, adapters, _, completed, _ = stage.restore(False)
    if completed != steps:
        raise ValueError("Checkpoint changed during witness recovery")
    with stage.jt.no_grad():
        words = stage.frozen_text(base, adapters)
        parts = []
        for group in chunks(rows, stage.a.micro):
            images = stage.model.tail(stage.pixels(stage.test, group), "v", base, adapters)
            parts.append(((stage.scale * images) @ words.transpose(0, 1)).numpy())
    return np.concatenate(parts, axis=0)


def run(a):
    manifest, names, steps = check_source(a)
    rows = np.arange(min(8, len(manifest["image_ids_test"])))
    target = a.stage / "live_logits.npz"
    checkpoint = a.stage / "training.npz"
    with np.load(checkpoint, allow_pickle=False) as record:
        done = int(record["step"])
        if done != steps or record["losses"].shape != (steps,) or not np.isfinite(record["losses"]).all():
            raise ValueError(f"Expected completed training at step {steps}; checkpoint step={done}")

    existing = None
    if target.is_file():
        existing = verify_scores(target, rows, manifest["classes"])
    if a.verify_only and existing is None:
        raise FileNotFoundError("Read-only verification needs an existing witness")
    stage = None
    recovered = False
    if existing is None or a.verify_only:
        stage = load_stage(a, manifest, names)
        scores = restored_scores(stage, rows, steps)
        if scores.shape != (len(rows), manifest["classes"]) or not np.isfinite(scores).all():
            raise ValueError("Invalid restored active-adapter logits")
        if existing is not None:
            delta = float(np.abs(existing - scores).max())
            if delta > 0.005:
                raise ArithmeticError(f"Restored and original active logits differ by {delta}")
            print(json.dumps(dict(mode="read_only_recompute", rows=len(rows), classes=scores.shape[1],
                                  steps=steps, max_abs_score_difference=delta)))
            return
        recovered = install_if_missing(target, dict(rows=rows, scores=scores,
            source="restored_active_adapters_from_final_checkpoint", training_step=steps,
            train_sha256=sha(checkpoint), initial_sha256=sha(a.stage/"initial.npz"),
            manifest_sha256=sha(a.stage/"manifest.json")))
        verify_scores(target, rows, manifest["classes"])

    if a.ensure_test:
        result = read(a.stage / "test.json") if (a.stage / "test.json").is_file() else {}
        if (recovered or result.get("training_step") != steps or
                result.get("n") != len(manifest["test_targets"]) or
                result.get("reload_rows") != len(rows) or
                not np.isfinite(result.get("reload_max_abs_logit", np.inf)) or
                result["reload_max_abs_logit"] > 0.005 or
                not (a.stage / "test_predictions.npz").is_file()):
            if stage is None:
                stage = load_stage(a, manifest, names)
            stage.evaluate()
    print(json.dumps(dict(mode="restored_active" if recovered else "kept_existing", steps=steps, rows=len(rows))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", type=Path, default=HERE/"完整第一域")
    p.add_argument("--data", type=Path, default=HERE/"fgvc-aircraft-2013b"/"data")
    p.add_argument("--project", type=Path, default=PREVIOUS)
    p.add_argument("--smoke", action="store_true", help="Allow a separately archived small first domain")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--verify-only", action="store_true", help="Recompute and compare with an existing witness without writing")
    modes.add_argument("--ensure-test", action="store_true", help="Run the original merged test when reload evidence is missing")
    run(p.parse_args())
