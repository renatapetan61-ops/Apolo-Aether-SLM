"""Small, reproducible byte-level training run on curated real text."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import tensorflow as tf
import yaml
from apolo_aether.model import ApoloAetherDecoder

def load_records(path):
    texts = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            text = str(item.get("text") or "").strip()
            if text:
                texts.append(text)
    if not texts:
        raise ValueError(f"No training text found in {path}")
    return texts

def encode_byte_tokens(texts, sequence_length):
    stream = b"\n".join(text.encode("utf-8") for text in texts)
    ids = np.frombuffer(stream, dtype=np.uint8).astype(np.int32) + 3
    usable = ((len(ids) - 1) // sequence_length) * sequence_length
    if usable < sequence_length:
        raise ValueError("Corpus is too small for configured sequence length.")
    ids = ids[:usable + 1]
    x = np.stack([ids[i:i + sequence_length] for i in range(0, usable, sequence_length)])
    y = np.stack([ids[i + 1:i + sequence_length + 1] for i in range(0, usable, sequence_length)])
    return x.astype(np.int32), y.astype(np.int32)

def run(config):
    seed = int(config.get("seed", 1337))
    tf.keras.utils.set_random_seed(seed)
    training = config["training"]
    data_path = Path(training["data_path"])
    texts = load_records(data_path)
    x, y = encode_byte_tokens(texts, int(config["model"]["sequence_length"]))
    dataset = (tf.data.Dataset.from_tensor_slices((x, y))
        .shuffle(min(len(x), 4096), seed=seed, reshuffle_each_iteration=True)
        .batch(int(training["batch_size"]), drop_remainder=False)
        .repeat().prefetch(tf.data.AUTOTUNE))
    model = ApoloAetherDecoder(**config["model"])
    optimizer = tf.keras.optimizers.AdamW(
        learning_rate=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]))
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    iterator, losses = iter(dataset), []
    for step in range(int(training["steps"])):
        inputs, targets = next(iterator)
        with tf.GradientTape() as tape:
            logits = model(inputs, training=True)
            loss = loss_fn(targets, logits)
        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients((g, v) for g, v in zip(gradients, model.trainable_variables) if g is not None)
        losses.append(float(loss.numpy()))
        if (step + 1) % max(1, min(25, int(training["steps"]))) == 0:
            print(f"step={step + 1} loss={losses[-1]:.4f}", flush=True)
    output_dir = Path(training["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    weights_path = output_dir / "apolo_aether_ptbr.weights.h5"
    model.save_weights(weights_path)
    result = {
        "training_type": "real_data_initial_experiment",
        "dataset": "SemFence PT-BR Sentences (filtered by row-level license)",
        "dataset_file": str(data_path),
        "dataset_file_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "records": len(texts), "training_sequences": int(len(x)),
        "sequence_length": int(config["model"]["sequence_length"]),
        "steps": len(losses), "initial_loss": losses[0], "final_loss": losses[-1],
        "optimizer": "AdamW", "weights_file": weights_path.name,
        "warning": "Small PT-BR seed-corpus experiment only; not multilingual pretraining or a general-purpose model.",
    }
    (output_dir / "training_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/real_data.yaml")
    args = parser.parse_args()
    run(yaml.safe_load(Path(args.config).read_text(encoding="utf-8")))

if __name__ == "__main__":
    main()
