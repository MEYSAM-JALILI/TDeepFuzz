"""
process_model.py -- inspect a saved model's weight file (.h5 / .weights.h5)

COMPATIBILITY FIX: the original assumed a fixed structure -- a top-level
"model_weights" group, with layer names directly containing weight datasets.
That matches Keras 2's legacy full-model save format (model.save(...)), but
train.py here uses model.save_weights("transformer_N.weights.h5"), which is
Keras 3's newer weights-only format -- its internal H5 layout is different
and is not guaranteed to have a top-level "model_weights" group at all.
Since h5py could not be installed in the sandbox (blocked, like tensorflow/
torch/pyflakes -- nothing installs right now), this could not be tested
against a real file either way.

Fixed by walking the WHOLE file with h5py's own visititems() and collecting
every actual Dataset found, regardless of how deeply it's nested or what the
top-level group is called. This works for both the old and new format, so
it doesn't matter which one your h5py version actually produced.

Run this on your real transformer_5.weights.h5 (or the old s2s.h5, if you
still want to confirm what that one was) and send me the output -- that's
still the fastest way to settle what a saved file actually contains.
"""
import os
import h5py
import numpy as np
import pandas as pd


def validate_h5_file(filename):
    if not os.path.exists(filename):
        print(f"Error: File {filename} does not exist.")
        return False
    try:
        with h5py.File(filename, "r"):
            pass
        return True
    except OSError as e:
        print(f"Error: Could not open file {filename}. {e}")
        return False


def list_model_weights(filename):
    """Print every dataset path found anywhere in the file, with its shape.
    Works regardless of the file's internal group structure."""
    if not validate_h5_file(filename):
        return

    found = []

    def visitor(name, obj):
        if isinstance(obj, h5py.Dataset):
            found.append((name, obj.shape))

    with h5py.File(filename, "r") as f:
        f.visititems(visitor)

    if not found:
        print(f"No weight datasets found in {filename}. Is this really a "
              f"Keras weights file?")
        return

    print(f"Datasets in {filename}:")
    for name, shape in found:
        print(f"- {name}  shape={shape}")

    # A quick, very rough hint at architecture family, just from names seen:
    names_joined = " ".join(n for n, _ in found).lower()
    if "multi_head_attention" in names_joined or "attention" in names_joined:
        print("\n-> Contains attention layers: looks like the Transformer model.")
    elif "lstm" in names_joined or "bidirectional" in names_joined:
        print("\n-> Contains LSTM layers: looks like the LSTM (DeepFuzz-style) model.")
    else:
        print("\n-> Could not tell from layer names alone; check the list above.")


def extract_weights_to_csv(filename, output_csv="model_weights.csv"):
    if not validate_h5_file(filename):
        return

    extracted_data = []

    def visitor(name, obj):
        if isinstance(obj, h5py.Dataset):
            weight_data = np.array(obj)
            extracted_data.append([name, weight_data.shape, weight_data.size])

    with h5py.File(filename, "r") as f:
        print("Extracting weights...")
        f.visititems(visitor)

    df = pd.DataFrame(extracted_data, columns=["Dataset Path", "Shape", "Size"])
    df.to_csv(output_csv, index=False)
    print(f"Model weights saved to {output_csv}")
    print(f"Total parameters across all datasets found: {df['Size'].sum():,}")


if __name__ == "__main__":
    filename = "transformer_5.weights.h5"  # the redesigned Transformer's final checkpoint
    list_model_weights(filename)
    extract_weights_to_csv(filename)
