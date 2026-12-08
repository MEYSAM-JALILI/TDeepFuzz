"""
pre.py -- training-data preparation (sliding window over the GCC test suite)

You had two slightly different versions of this file: one whose target
column was a full MAXLEN-length shifted window, and one (with the more
specific `./gcc/gcc/testsuite` path that matches every other script) whose
target column is a single next character. This file uses the single-next-
character version -- standard for character-level generation, and it avoids
a subtle bug: wrapping a full MAXLEN-length target in "\t"..."\n" markers
(as train.py does) produces a MAXLEN+2-length string, which the old training
script's fixed-MAXLEN vectorization would silently truncate, always cutting
off the "\n" end marker. See train.py's DECODER_MAXLEN comment for the fix
that makes this safe either way -- but a single next-character target avoids
the problem at the source.

CONCURRENCY FIX: the previous version had worker processes (running under
multiprocessing.Pool) call print() directly -- both the actual data pairs
(inside generate_training_data) and error messages (inside process_file).
Multiple OS processes writing to the same inherited stdout at the same time
is not guaranteed to interleave cleanly line-by-line; Python's print() can
issue more than one underlying write() per call, so two workers' output can
end up woven together mid-line. Since stdout here is redirected straight
into the 'pair' file that train.py reads, that risk lands directly in the
training data. This version has worker processes RETURN their pairs instead
of printing them; only the main process (single-threaded, after pool.map()
has fully finished) ever writes pair data to stdout, in a plain sequential
loop. All diagnostic/error/progress output goes to stderr instead, so nothing
but real "input\tchar" lines ever reaches stdout -- and by extension, the
'pair' file. Errors previously went to stdout too, which would otherwise
already have been corrupting the pair file even in a single-process run.

Behavior otherwise unchanged and re-tested (see test log): same sliding
window, same step, same pair contents -- only *where* the printing happens
was restructured.

Writes results to stdout as "input_seq\tnext_char" lines -- redirect this to
a file named 'pair' to feed train.py, e.g.:
    python pre.py > pair
"""
import os
import re
import sys
import multiprocessing
import preprocess as pp

MAXLEN = 50
STEP = 5  # NOT in the thesis -- carried over from the existing code unchanged.
TESTSUITE_PATH = "./gcc/gcc/testsuite"


def generate_training_data(text):
    """Return (prefix, next_char) pairs via a sliding window, step=STEP.
    Pure computation only -- no I/O -- so it's safe to call from any
    worker process regardless of how many run concurrently."""
    pairs = []
    for i in range(0, len(text) - MAXLEN - 1, STEP):
        input_seq = text[i: i + MAXLEN]
        output_char = text[i + MAXLEN]
        input_seq = re.sub(r"[\n\t]", " ", input_seq)
        output_char = re.sub(r"[\n\t]", " ", output_char)
        pairs.append((input_seq, output_char))
    return pairs


def process_file(file):
    """Runs inside a worker process. Returns a list of (input, output) pairs
    (possibly empty) -- never prints to stdout. Any problems are reported to
    stderr so they cannot land inside the redirected 'pair' file."""
    if any(ext in file for ext in ["nocomment", "nospace", "nomacro", "raw"]):
        try:
            os.remove(file)
        except FileNotFoundError:
            pass
        return []

    if not file.endswith((".c", ".h", ".C")):
        return []

    try:
        with open(file, "r", encoding="utf-8") as f:
            text = f.read()

        text = pp.remove_comment(text)
        text = pp.replace_macro(text, file)
        text = pp.remove_space(text)

        if pp.verify_correctness(text, file, "nospace"):
            return generate_training_data(text)
        return []

    except Exception as e:
        print(f"Error processing file {file}: {e}", file=sys.stderr)
        return []


def process_files_parallel():
    files = []
    for root, _, f_names in os.walk(TESTSUITE_PATH):
        for f in f_names:
            files.append(os.path.join(root, f))

    with multiprocessing.Pool(processes=os.cpu_count()) as pool:
        results = pool.map(process_file, files)  # list of pair-lists, one per file

    # Only the main process writes to stdout, strictly sequentially, only
    # after every worker has fully finished -- no concurrent writers, ever.
    valid_file_count = 0
    for pairs in results:
        if pairs:
            valid_file_count += 1
            for input_seq, output_char in pairs:
                print(f"{input_seq}\t{output_char}")

    print(f"Total Valid Files: {valid_file_count}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    process_files_parallel()
