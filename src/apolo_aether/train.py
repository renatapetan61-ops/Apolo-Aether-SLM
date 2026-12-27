"""Reproducible smoke/starter training entry point."""

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
import yaml

from apolo_aether.model import ApoloAetherDecoder


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def build_synthetic_data(samples: int, sequence_length: int, seed: int):
    # Synthetic byte-token IDs are for pipeline validation only, not model pretraining.
    rng = np.random.default_rng(seed)
    tokens = rng.integers(3, 259, size=(samples, sequence_length + 1), dtype=np.int32)
    return tf.data.Dataset.from_tensor_slices((tokens[:, :-1], tokens[:, 1:]))


def run_training(config: dict):
    seed = int(config.get("seed", 1337))
    tf.keras.utils.set_random_seed(seed)
    model_cfg = config["model"]
    train_cfg = config["training"]
    model = ApoloAetherDecoder(**model_cfg)
    optimizer = tf.keras.optimizers.AdamW(
        learning_rate=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    dataset = build_synthetic_data(
        samples=max(32, int(train_cfg["batch_size"]) * 4),
        sequence_length=int(model_cfg["sequence_length"]),
        seed=seed,
    )
    dataset = dataset.shuffle(128, seed=seed).batch(int(train_cfg["batch_size"])).repeat()
    output_dir = Path(train_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    iterator = iter(dataset)
    for step in range(int(train_cfg["steps"])):
        inputs, targets = next(iterator)
        with tf.GradientTape() as tape:
            logits = model(inputs, training=True)
            loss = loss_fn(targets, logits)
        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        if (step + 1) % max(1, min(100, int(train_cfg["steps"]))) == 0:
            print(f"step={step + 1} loss={float(loss.numpy()):.4f}")

    model.save_weights(output_dir / "apolo_aether.weights.h5")
    print(f"Smoke/starter run complete. Weights saved to {output_dir}.")
    print("Synthetic-data weights are not a pretrained or useful general-purpose model.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/smoke.yaml")
    args = parser.parse_args()
    run_training(load_config(args.config))


if __name__ == "__main__":
    main()
