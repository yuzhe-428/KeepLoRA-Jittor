"""Export the current merged model and update the previous domain's feature-space protection."""
from pathlib import Path

import numpy as np
from train_stage import atomic_json, atomic_npz, chunks, label, sha


def export_memory(stage, merged, prior_basis, out, steps, micro, domain):
    import jittor as jt
    from jittor_run import update_basis
    with jt.no_grad():
        # Each original full minibatch contributes one token-by-position matrix.
        # The final incomplete batch is excluded, as in the author's accumulator.
        order = np.random.default_rng(stage.a.seed+1).permutation(len(stage.train))
        logical = stage.a.batch
        n_batches = len(stage.train) // logical
        if n_batches == 0:
            raise ValueError("No complete logical batch")
        atomic_npz(out / "memory_order.npz", {"rows": order[:n_batches*logical]})
        # Recompute identical sample order on resume; partial matrices are never reused.
        scratch = out / "feature_workspace"
        scratch.mkdir(exist_ok=True)
        buffers = {}

        def add(tower, value, start, end, count, total_batches, eot=None):
            captured = {}
            stage.model.tail(value, tower, merged, collect=captured, end=eot).sync()
            for key, var in captured.items():
                arr = var.numpy()
                _, seq, width = arr.shape
                if key not in buffers:
                    buffers[key] = np.lib.format.open_memmap(scratch/(label(key)+".npy"), mode="w+",
                                                            dtype="float32",shape=(seq,count,width))
                part = np.transpose(arr,(1,0,2))
                buffers[key][:, start:end] += part / (seq*count*total_batches)

        for b in range(n_batches):
            group = order[b*logical:(b+1)*logical]
            for j in range(0, logical, micro):
                batch = group[j:j+micro]
                add("v", stage.pixels(stage.train, batch), j, j+len(batch), logical, n_batches)
            print(f"Collected vision {b+1}/{n_batches}", flush=True)
        for group in chunks(np.arange(len(stage.ends)), stage.a.text_chunk):
            start, end = int(group[0]), int(group[-1])+1
            add("t", stage.tokens[start:end], start, end, len(stage.ends), 1, stage.ends[group])
        protected = {}
        ranks = {}
        for key, stored in stage.model.weights.items():
            tower, index, part = key
            features = buffers[tower, index, "o" if part == "o" else "qkv"]
            matrix = jt.array(np.ascontiguousarray(features.reshape(-1,features.shape[-1]).T))
            basis = prior_basis(key, stored)
            extended = update_basis(basis, matrix)
            value = extended.numpy().copy()
            if not np.all(np.isfinite(value)):
                raise ValueError(f"Nonfinite basis for {key}")
            protected[label(key)] = value
            ranks[label(key)] = [basis.shape[1], value.shape[1]]
        atomic_npz(out / "merged_attention.npz", {label(k):v.numpy() for k,v in merged.items()})
        atomic_npz(out / "history_basis.npz", protected)
        atomic_json(out / "boundary.json", dict(training_steps=steps, classes=len(stage.ends),
                    domain=domain, projections=len(ranks), memory_seed=stage.a.seed+1, feature_threshold=.99,
                    calibration_samples=n_batches*logical, ranks=ranks,
                    merged_sha256=sha(out/"merged_attention.npz"), basis_sha256=sha(out/"history_basis.npz")))
        # These private scratch arrays can be regenerated exactly from the stage and memory order.
        paths = [Path(buf.filename) for buf in buffers.values()]
        buffers.clear()
        if "features" in locals():
            del features
        for path in paths:
            if path.parent == scratch and path.is_file():
                path.unlink()
        print(f"Saved cross-domain checkpoint for {len(ranks)} attention projections", flush=True)
