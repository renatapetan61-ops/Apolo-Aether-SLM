"""Small causal Transformer baseline implemented with TensorFlow/Keras."""

import tensorflow as tf


class DecoderBlock(tf.keras.layers.Layer):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, **kwargs):
        super().__init__(**kwargs)
        self.attention = tf.keras.layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=d_model // num_heads, dropout=0.0
        )
        self.norm1 = tf.keras.layers.LayerNormalization(epsilon=1e-5)
        self.norm2 = tf.keras.layers.LayerNormalization(epsilon=1e-5)
        self.ffn = tf.keras.Sequential(
            [
                tf.keras.layers.Dense(d_ff, activation=tf.nn.gelu),
                tf.keras.layers.Dense(d_model),
            ]
        )

    def call(self, x, training=False):
        attended = self.attention(x, x, use_causal_mask=True, training=training)
        x = self.norm1(x + attended)
        return self.norm2(x + self.ffn(x, training=training))


class ApoloAetherDecoder(tf.keras.Model):
    def __init__(
        self,
        vocab_size: int = 259,
        sequence_length: int = 512,
        d_model: int = 512,
        num_heads: int = 8,
        num_layers: int = 8,
        d_ff: int = 2048,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if d_model % num_heads:
            raise ValueError("d_model must be divisible by num_heads")
        self.token_embedding = tf.keras.layers.Embedding(vocab_size, d_model)
        self.position_embedding = tf.keras.layers.Embedding(sequence_length, d_model)
        self.blocks = [
            DecoderBlock(d_model, num_heads, d_ff, name=f"decoder_{i}")
            for i in range(num_layers)
        ]
        self.final_norm = tf.keras.layers.LayerNormalization(epsilon=1e-5)
        self.lm_head = tf.keras.layers.Dense(vocab_size)

    def call(self, token_ids, training=False):
        length = tf.shape(token_ids)[1]
        positions = tf.range(start=0, limit=length, delta=1)
        x = self.token_embedding(token_ids) + self.position_embedding(positions)[None, :, :]
        for block in self.blocks:
            x = block(x, training=training)
        return self.lm_head(self.final_norm(x))
