"""Compare independently encoded image/text features and the task-memory statistics."""
import json
from pathlib import Path
import numpy as np


def main():
    root = Path(__file__).resolve().parent
    results = {}
    with np.load(root/"data/inputs.npz") as pixels, np.load(root/"data/fixture.npz") as ref, np.load(root/"data/jittor_fixture.npz") as port:
        for name in ("text_features", "x_train", "x_test", "res_train", "res_test", "mem0", "mem1", "embedding_train", "embedding_test"):
            array = port[name]
            original = pixels["reference_image_features_" + name.split("_")[-1]] if name.startswith("embedding_") else ref[name]
            if array.shape != original.shape:
                raise ValueError(name)
            results[name] = dict(shape=list(array.shape), max_abs=float(np.abs(array-original).max()),
                                 mean_abs=float(np.abs(array-original).astype("float64").mean()))
        results["indices_and_targets_match"] = all(np.array_equal(ref[s], port[s]) for s in ("task_train", "task_test", "y_train","y_test"))
    dest = root/"results/native_features.json"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

