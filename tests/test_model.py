import tensorflow as tf

from apolo_aether.model import ApoloAetherDecoder


def test_decoder_output_shape():
    model = ApoloAetherDecoder(
        vocab_size=259,
        sequence_length=16,
        d_model=32,
        num_heads=4,
        num_layers=1,
        d_ff=64,
    )
    tokens = tf.ones((2, 16), dtype=tf.int32)
    logits = model(tokens)
    assert tuple(logits.shape) == (2, 16, 259)
