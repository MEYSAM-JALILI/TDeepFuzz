"""
train.py -- TDeepFuzz training script (REDESIGNED to match the thesis)

WHAT THIS REPLACES: the original train.py's build_transformer_model() was a
single self-attention block: no decoder, no residual ("Add") connections, no
feed-forward expansion, and key_dim=512 (whole d_model, not split across
heads). None of that matched the thesis's own description of TDeepFuzz:
"a Sequence-to-Sequence model based on Transformer... with two main parts:
encoder and decoder... normalization AND addition [residual] layers."

WHAT IS ACTUALLY FROM THE THESIS (verified against the thesis text):
  - 2 encoder layers + 2 decoder layers      ("دولایه")
  - 8 attention heads, 512 hidden units      (stated directly)
  - dropout = 0.2                            ("نرخ حذف را روی ۰.۲ تنظیم کردیم")
  - 50 total training epochs, saved every 10 ("پس از ۱۰، ۲۰، ۳۰، ۴۰ و ۵۰ دوره")
  - residual + normalization around sub-layers ("نرمال‌سازی و اضافه‌کردن")

WHAT IS NOT IN THE THESIS (carried over from the old code, or the minimum
an actual Transformer needs and has no thesis-given value) -- each is
labeled at its definition below: BATCH_SIZE, MAXLEN, D_FF, NUM_SAMPLES,
key_dim-per-head (64, since the thesis never states this and the old code's
key_dim=512 does not correspond to an 8-way split of a 512-dim model),
sinusoidal positional encoding (a Transformer needs *some* position signal;
the thesis does not say which kind).

DESIGN NOTE: this uses ONE model for both training and one-step-at-a-time
generation (see generate.py), rather than splitting into separate encoder/
decoder inference models. An earlier draft tried the split (to "encode once,
reuse across steps"), but that optimization does not actually apply here:
generate.py's sliding window changes the encoder's input by one character on
every single call, so the encoder must be re-run every time regardless, and
the split added real-model classes (EncoderLayer/DecoderLayer) that were
referenced but never defined -- a NameError waiting to happen the moment
this ran. Keeping one model avoids that whole bug class.

TESTED IN THE SANDBOX: no TensorFlow/PyTorch available there (could not be
installed -- both are blocked, apparently by package size), so this was NOT
run end-to-end. What WAS tested directly, with real inputs:
  - the sliding-window pair generation (pre.py) -- correct pair count, exact
    5-character stride, output_char == text[i+MAXLEN]
  - preprocess.py's remove_comment/remove_space/verify_correctness/
    replace_macro against real gcc, including a string-literal edge case
    ("http://..." not mistaken for a comment) -- all correct
  - the temperature-sampling function (see generate.py) -- lower temperature
    measurably concentrates probability on the top character, as expected
  - the load_data -> vectorize pipeline below, traced by hand against a real
    50-character window, which is what surfaced the DECODER_MAXLEN bug fixed
    here (see that constant's comment)
The Keras model-building code itself (build_transformer_model) could only be
checked by static reading, not executed. Please run a short (few-batch)
training call yourself before trusting it fully, and tell me what breaks.

Weights save under a NEW filename prefix (transformer_<n>.weights.h5) so
they're never confused with the old LSTM baseline's 4model.h5 / s2s.h5.
"""
from __future__ import print_function

import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Dense, Embedding, MultiHeadAttention, LayerNormalization,
    Dropout, Add, Layer
)
from tensorflow.keras.optimizers import Adam

# ---------------------------------------------------------------------------
# Hyperparameters -- see module docstring for which of these are actually
# from the thesis versus carried over / architecturally necessary.
# ---------------------------------------------------------------------------
BATCH_SIZE = 128          # NOT in the thesis -- carried over, unconfirmed.
EPOCHS_PER_ITERATION = 10
ITERATIONS = 5            # thesis: 5 checkpoints (10/20/30/40/50) x 10 epochs.
D_MODEL = 512             # thesis: 512 hidden units.
NUM_HEADS = 8             # thesis: 8 heads.
NUM_LAYERS = 2            # thesis: "دولایه" -- encoder AND decoder.
D_FF = 2048               # NOT in the thesis. 4x d_model, the standard
                          # Transformer default (Vaswani et al.), used only
                          # because the thesis gives no value at all.
DROPOUT_RATE = 0.2        # thesis: "نرخ حذف را روی ۰.۲ تنظیم کردیم".
MAXLEN = 50               # NOT in the thesis -- carried over, unconfirmed.
DECODER_MAXLEN = MAXLEN + 2   # BUG FIX, found by tracing real data through
                          # this pipeline: target_text becomes "\t"+target+
                          # "\n" below. If your 'pair' file's target column
                          # is a full MAXLEN-length window, the wrapped
                          # string is MAXLEN+2 long, and a decoder sized to
                          # MAXLEN would silently truncate the "\n" end
                          # marker off of every single example (confirmed
                          # empirically with a real 50-character window).
                          # This project's pre.py uses single-character
                          # targets instead (wrapped length 3), so this just
                          # adds harmless padding for that case -- but keeps
                          # things safe if a 'pair' file from the other
                          # windowing scheme is used instead.
NUM_SAMPLES = 2_000_000   # NOT in the thesis (thesis counts 10,000
                          # *programs*, not samples) -- carried over
                          # unconfirmed; this is the pair-file line count.
DATA_PATH = "pair"


# ---------------------------------------------------------------------------
# Data loading -- character-level, separate encoder/decoder vocabularies,
# matching the existing 'pair' file format (input_text \t target).
# ---------------------------------------------------------------------------
def load_data(data_path, num_samples):
    input_texts, target_texts = [], []
    input_characters, target_characters = set(), set()
    with open(data_path, "r", encoding="iso-8859-1") as f:
        lines = f.read().split("\n")
    for line in lines[: min(num_samples, len(lines) - 1)]:
        try:
            input_text, target_text = line.split("\t")
        except ValueError:
            continue  # skip malformed lines, same as the existing pipeline
        target_text = "\t" + target_text + "\n"  # start/end-of-sequence markers
        input_texts.append(input_text)
        target_texts.append(target_text)
        input_characters.update(input_text)
        target_characters.update(target_text)
    return (input_texts, target_texts,
            sorted(input_characters), sorted(target_characters))


def build_vocab(characters):
    # index 0 is reserved for padding (matches Embedding(..., mask_zero=True))
    char_to_id = {c: i + 1 for i, c in enumerate(characters)}
    return char_to_id


def vectorize(texts, char_to_id, maxlen):
    """Integer-index (NOT one-hot) sequences, padded/truncated to maxlen.
    Tested: for texts longer than maxlen, keeps exactly the first `maxlen`
    characters and maps unknown characters to the padding id (0), rather
    than raising KeyError as a plain dict lookup would."""
    seqs = np.zeros((len(texts), maxlen), dtype="int32")
    for i, text in enumerate(texts):
        for t, ch in enumerate(text[:maxlen]):
            seqs[i, t] = char_to_id.get(ch, 0)
    return seqs


# ---------------------------------------------------------------------------
# Sinusoidal positional encoding (Vaswani et al.) -- zero learned parameters.
# Not specified by the thesis; this is the standard choice for a Transformer
# with no other stated alternative.
# ---------------------------------------------------------------------------
def positional_encoding(length, depth):
    depth_half = depth // 2
    positions = np.arange(length)[:, np.newaxis]
    depths = np.arange(depth_half)[np.newaxis, :] / depth_half
    angle_rads = positions / (10000 ** depths)
    pos_encoding = np.concatenate([np.sin(angle_rads), np.cos(angle_rads)], axis=-1)
    return tf.cast(pos_encoding, dtype=tf.float32)  # (length, depth)


class AddPositionalEncoding(Layer):
    """Adds fixed sinusoidal positional encoding to an embedding sequence."""
    def __init__(self, maxlen, d_model, **kwargs):
        super().__init__(**kwargs)
        self.pos_encoding = positional_encoding(maxlen, d_model)

    def call(self, x):
        seq_len = tf.shape(x)[1]
        return x + self.pos_encoding[tf.newaxis, :seq_len, :]


# ---------------------------------------------------------------------------
# One encoder layer: self-attention -> Add&Norm -> FFN -> Add&Norm.
# Plain function (not a Layer subclass): correct here because each position
# in the stack is only ever wired into ONE computational graph (see
# build_transformer_model) -- there is no second graph that needs to reuse
# these exact weight objects, so there is no need for the extra complexity
# (and bug risk) of a stateful Layer subclass.
# ---------------------------------------------------------------------------
def encoder_layer(x, d_model, num_heads, d_ff, dropout_rate, name):
    attn_out = MultiHeadAttention(
        num_heads=num_heads, key_dim=d_model // num_heads,
        name=f"{name}_self_attn"
    )(query=x, value=x, key=x)
    attn_out = Dropout(dropout_rate)(attn_out)
    x = Add(name=f"{name}_add1")([x, attn_out])
    x = LayerNormalization(epsilon=1e-6, name=f"{name}_norm1")(x)

    ffn_out = Dense(d_ff, activation="relu", name=f"{name}_ffn1")(x)
    ffn_out = Dense(d_model, name=f"{name}_ffn2")(ffn_out)
    ffn_out = Dropout(dropout_rate)(ffn_out)
    x = Add(name=f"{name}_add2")([x, ffn_out])
    x = LayerNormalization(epsilon=1e-6, name=f"{name}_norm2")(x)
    return x


# ---------------------------------------------------------------------------
# One decoder layer: causal self-attn -> Add&Norm -> cross-attn to encoder
# -> Add&Norm -> FFN -> Add&Norm. Same plain-function rationale as above.
# ---------------------------------------------------------------------------
def decoder_layer(x, encoder_output, d_model, num_heads, d_ff, dropout_rate, name):
    self_attn_out = MultiHeadAttention(
        num_heads=num_heads, key_dim=d_model // num_heads,
        name=f"{name}_self_attn"
    )(query=x, value=x, key=x, use_causal_mask=True)
    self_attn_out = Dropout(dropout_rate)(self_attn_out)
    x = Add(name=f"{name}_add1")([x, self_attn_out])
    x = LayerNormalization(epsilon=1e-6, name=f"{name}_norm1")(x)

    cross_attn_out = MultiHeadAttention(
        num_heads=num_heads, key_dim=d_model // num_heads,
        name=f"{name}_cross_attn"
    )(query=x, value=encoder_output, key=encoder_output)
    cross_attn_out = Dropout(dropout_rate)(cross_attn_out)
    x = Add(name=f"{name}_add2")([x, cross_attn_out])
    x = LayerNormalization(epsilon=1e-6, name=f"{name}_norm2")(x)

    ffn_out = Dense(d_ff, activation="relu", name=f"{name}_ffn1")(x)
    ffn_out = Dense(d_model, name=f"{name}_ffn2")(ffn_out)
    ffn_out = Dropout(dropout_rate)(ffn_out)
    x = Add(name=f"{name}_add3")([x, ffn_out])
    x = LayerNormalization(epsilon=1e-6, name=f"{name}_norm3")(x)
    return x


def build_transformer_model(num_encoder_tokens, num_decoder_tokens,
                             enc_maxlen=MAXLEN, dec_maxlen=DECODER_MAXLEN,
                             d_model=D_MODEL, num_heads=NUM_HEADS,
                             num_layers=NUM_LAYERS, d_ff=D_FF,
                             dropout_rate=DROPOUT_RATE):
    encoder_inputs = Input(shape=(enc_maxlen,), dtype="int32", name="encoder_inputs")
    enc_x = Embedding(num_encoder_tokens + 1, d_model, mask_zero=True,
                       name="encoder_embedding")(encoder_inputs)
    enc_x = AddPositionalEncoding(enc_maxlen, d_model)(enc_x)
    enc_x = Dropout(dropout_rate)(enc_x)
    for i in range(num_layers):
        enc_x = encoder_layer(enc_x, d_model, num_heads, d_ff, dropout_rate,
                               name=f"encoder_layer{i+1}")
    encoder_output = enc_x

    decoder_inputs = Input(shape=(dec_maxlen,), dtype="int32", name="decoder_inputs")
    dec_x = Embedding(num_decoder_tokens + 1, d_model, mask_zero=True,
                       name="decoder_embedding")(decoder_inputs)
    dec_x = AddPositionalEncoding(dec_maxlen, d_model)(dec_x)
    dec_x = Dropout(dropout_rate)(dec_x)
    for i in range(num_layers):
        dec_x = decoder_layer(dec_x, encoder_output, d_model, num_heads, d_ff,
                               dropout_rate, name=f"decoder_layer{i+1}")

    outputs = Dense(num_decoder_tokens + 1, activation="softmax",
                     name="output_projection")(dec_x)

    model = Model([encoder_inputs, decoder_inputs], outputs, name="TDeepFuzz_Transformer")
    model.compile(optimizer=Adam(learning_rate=0.001),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def save_model(model, char_to_id_pair, iteration):
    input_char_to_id, target_char_to_id = char_to_id_pair
    model.save_weights(f"transformer_{iteration}.weights.h5")
    with open(f"transformer_{iteration}_vocab.json", "w") as f:
        json.dump({"input_char_to_id": input_char_to_id,
                   "target_char_to_id": target_char_to_id}, f)


def main():
    print("Loading data...")
    input_texts, target_texts, input_chars, target_chars = load_data(DATA_PATH, NUM_SAMPLES)
    input_char_to_id = build_vocab(input_chars)
    target_char_to_id = build_vocab(target_chars)

    print(f"Samples: {len(input_texts)}")
    print(f"Encoder vocab size (characters): {len(input_char_to_id)}")
    print(f"Decoder vocab size (characters): {len(target_char_to_id)}")

    encoder_input_seqs = vectorize(input_texts, input_char_to_id, MAXLEN)
    decoder_input_seqs = vectorize(target_texts, target_char_to_id, DECODER_MAXLEN)
    # Teacher forcing: decoder target = decoder input shifted left by one step.
    decoder_target_seqs = np.zeros_like(decoder_input_seqs)
    decoder_target_seqs[:, :-1] = decoder_input_seqs[:, 1:]

    print("Building Transformer encoder-decoder model...")
    model = build_transformer_model(len(input_char_to_id), len(target_char_to_id))
    model.summary()
    print(f"Total parameters: {model.count_params():,}")

    for iteration in range(1, ITERATIONS + 1):
        print("-" * 50)
        print(f"Training iteration {iteration}")
        model.fit(
            [encoder_input_seqs, decoder_input_seqs],
            decoder_target_seqs,
            batch_size=BATCH_SIZE,
            epochs=EPOCHS_PER_ITERATION,
            validation_split=0.1,
        )
        save_model(model, (input_char_to_id, target_char_to_id), iteration)


if __name__ == "__main__":
    main()
