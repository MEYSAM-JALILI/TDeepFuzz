"""
generate.py -- TDeepFuzz generation/evaluation script (REDESIGNED)

WHAT THIS REPLACES: the previous generate.py loaded a Bidirectional-LSTM
encoder-decoder (model.load_weights("4model.h5")) -- i.e. it evaluated the
DeepFuzz-style LSTM baseline, not a Transformer, even though this is the
script that actually runs G1/G2/G3 and computes the pass rate reported as
"TDeepFuzz." This version loads the Transformer from the redesigned train.py
instead.

BUG FIX IN decode_sequence: an earlier draft of this redesign had
decode_sequence loop up to MAXLEN times per call, trying to build up a
multi-character string in a variable (`_decoded_so_far`) that was read
before it was reliably assigned on some paths -- while every *caller*
(synthesis(), below) already assumes decode_sequence returns exactly ONE
character per call (that's what "prefix = prefix[1:] + next_char" requires:
drop one character, add exactly one back). The fix removes the loop
entirely: since only ONE character is ever needed, decode_sequence now does
exactly one model.predict() call and reads the prediction at decoder
position 0 (the position right after the start token). This is both the bug
fix and a large efficiency win -- one forward pass per character instead of
up to fifty.

The generation logic itself (synthesis(), sample(), the g1/g2/g3 modes, the
nosample/sample/samplespace temperatures, and the evaluation loop) is
UNCHANGED from the existing, already-thesis-matching script.

TESTED IN THE SANDBOX: decode_sequence's control flow and array shapes were
traced against a stub model object (see test log) standing in for the real
Keras model, confirming no crashes / correct shapes / exactly one character
returned per call. The REAL model's predictions were obviously not tested
(no TensorFlow available in the sandbox) -- only the surrounding Python
logic. synthesis()/sample()/generate() are unchanged from your own
already-working script and were re-verified by re-reading, not changed.
"""
from __future__ import print_function

import json
import os
import random
import numpy as np
import preprocess as pp

from train import build_transformer_model, vectorize, MAXLEN, DECODER_MAXLEN

seed_path = "./gcc/gcc/testsuite"
max_num_line = 2
ITERATION_TO_LOAD = 5  # final checkpoint: 5 x 10 = 50 epochs, matching the
                       # thesis's "10, 20, 30, 40, 50" checkpoint schedule.

# ---------------------------------------------------------------------------
# Load vocabulary + rebuild model architecture, then load trained weights.
# ---------------------------------------------------------------------------
with open(f"transformer_{ITERATION_TO_LOAD}_vocab.json") as f:
    vocab = json.load(f)
input_char_to_id = vocab["input_char_to_id"]
target_char_to_id = vocab["target_char_to_id"]
reverse_target_char_index = {int(v): k for k, v in target_char_to_id.items()}

num_encoder_tokens = len(input_char_to_id)
num_decoder_tokens = len(target_char_to_id)

model = build_transformer_model(num_encoder_tokens, num_decoder_tokens)
try:
    model.load_weights(f"transformer_{ITERATION_TO_LOAD}.weights.h5")
    print("Transformer weights loaded successfully.")
except FileNotFoundError:
    print("Model file not found. Train the model first (train.py).")


def sample(preds, temperature=1.0):
    preds = np.asarray(preds).astype("float64")
    preds = np.log(preds + 1e-8) / temperature
    exp_preds = np.exp(preds)
    preds = exp_preds / np.sum(exp_preds)
    probas = np.random.multinomial(1, preds, 1)
    return int(np.argmax(probas))


def decode_sequence(prefix_text, temperature=1.0):
    """Predicts exactly the ONE character that follows prefix_text.
    One model.predict() call: encoder gets the prefix, decoder gets just the
    start token at position 0, and the prediction AT position 0 is the
    model's distribution over what comes right after that start token --
    i.e. the first (and, here, only) generated character."""
    encoder_seq = vectorize([prefix_text], input_char_to_id, MAXLEN)
    decoder_seq = np.zeros((1, DECODER_MAXLEN), dtype="int32")
    decoder_seq[0, 0] = target_char_to_id["\t"]

    preds = model.predict([encoder_seq, decoder_seq], verbose=0)
    next_token_logits = preds[0, 0, :]
    sampled_id = sample(next_token_logits, temperature)
    return reverse_target_char_index.get(sampled_id, " ")


# ---------------------------------------------------------------------------
# UNCHANGED from the existing, already-validated generate.py: G1/G2/G3
# generation strategies and nosample/sample/samplespace temperature modes.
# ---------------------------------------------------------------------------
def synthesis(text, gmode="g1", smode="nosample"):
    length = len(text)
    random.seed()

    if length < MAXLEN:
        return text

    if gmode == "g1":
        prefix_start = random.randrange(length - MAXLEN)
        prefix = text[prefix_start:prefix_start + MAXLEN]
        generated = prefix
        head = text[0:prefix_start]
        tail = text[prefix_start + MAXLEN:]
        cut_index = tail.find(";") + 1
        tail = tail[cut_index:]
        num_line = 0
        k = 0
        while num_line < max_num_line and k < 150:
            k += 1
            if smode == "nosample":
                next_char = decode_sequence(prefix, 1)
            elif smode == "sample":
                next_char = decode_sequence(prefix, 1.2)
            elif smode == "samplespace":
                if generated[-1] in [" ", ";"]:
                    next_char = decode_sequence(prefix, 1.2)
                else:
                    next_char = decode_sequence(prefix, 1)
            if next_char == ";":
                num_line += 1
            generated += next_char
            prefix = prefix[1:] + next_char
        text = head + generated + tail

    elif gmode == "g2":
        for _ in range(2):
            length = len(text)
            prefix_start = random.randrange(length - MAXLEN)
            prefix = text[prefix_start:prefix_start + MAXLEN]
            generated = prefix
            head = text[0:prefix_start]
            tail = text[prefix_start + MAXLEN:]
            cut_index = tail.find(";") + 1
            tail = tail[cut_index:]
            num_line = 0
            k = 0
            while num_line < max_num_line / 2 and k < 150:
                k += 1
                if smode == "nosample":
                    next_char = decode_sequence(prefix, 1)
                elif smode == "sample":
                    next_char = decode_sequence(prefix, 1.2)
                elif smode == "samplespace":
                    if generated[-1] in [" ", ";"]:
                        next_char = decode_sequence(prefix, 1.2)
                    else:
                        next_char = decode_sequence(prefix, 1)
                if next_char == ";":
                    num_line += 1
                generated += next_char
                prefix = prefix[1:] + next_char
            text = head + generated + tail

    elif gmode == "g3":
        prefix_start = random.randrange(length - MAXLEN)
        prefix = text[prefix_start:prefix_start + MAXLEN]
        generated = prefix
        head = text[0:prefix_start]
        tail = text[prefix_start + MAXLEN:]
        num_chop_line = 0
        while num_chop_line < max_num_line:
            cut_index = tail.find(";") + 1
            tail = tail[cut_index:]
            num_chop_line += 1
        num_line = 0
        k = 0
        while num_line < max_num_line and k < 150:
            k += 1
            if smode == "nosample":
                next_char = decode_sequence(prefix, 1)
            elif smode == "sample":
                next_char = decode_sequence(prefix, 1.2)
            elif smode == "samplespace":
                if generated[-1] in [" ", ";"]:
                    next_char = decode_sequence(prefix, 1.2)
                else:
                    next_char = decode_sequence(prefix, 1)
            if next_char == ";":
                num_line += 1
            generated += next_char
            prefix = prefix[1:] + next_char
        text = head + generated + tail

    print("-" * 50)
    print("head: ")
    print(head)
    print("generated: ")
    print(generated)
    print("tail: ")
    print(tail)
    return text


def generate():
    total_count = 0
    syntax_valid_count = 0
    files = []
    for root, _, f_names in os.walk(seed_path):
        for f in f_names:
            files.append(os.path.join(root, f))
    for file in files:
        if "deepfuzz" in file:
            continue
        if not file.endswith((".c", ".h", ".C")):
            continue
        try:
            text = open(file, "r").read()
            text = pp.replace_macro(text, file)
            text = pp.remove_comment(text)
            text = pp.remove_space(text)
            is_valid = pp.verify_correctness(text, file, "tdeepfuzz_original")
            if not is_valid:
                continue
            total_count += 1
            text = synthesis(text, "g1", "nosample")
            is_valid = pp.verify_correctness(text, file, "tdeepfuzz_g1_nosample")
            if is_valid:
                syntax_valid_count += 1
        except Exception as e:
            print(f"Error processing file {file}: {e}")
            continue
    pass_rate = syntax_valid_count / total_count if total_count > 0 else 0
    print("syntax_valid_count:", syntax_valid_count)
    print("total_count:", total_count)
    print("pass rate:", pass_rate)


if __name__ == "__main__":
    generate()
