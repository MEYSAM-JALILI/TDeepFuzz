"""
preprocess.py -- compiler-testing utilities (architecture-independent)

TESTED in the sandbox with real gcc (clang is not installed there, which is
exactly what surfaced one of the bugs below):
  - remove_comment: strips // and /* */ comments; verified a string literal
    containing "//" and "/*" is NOT corrupted (an easy way to break a naive
    comment-stripping regex).
  - replace_macro: correctly expands #define; fixed a race condition where
    it used a FIXED temp filename regardless of input file, so concurrent
    multiprocessing.Pool workers could read/write each other's temp files.
    Now derives a unique name from the filename + PID, and cleans up after
    itself (the original never deleted its temp files at all).
  - verify_correctness: fixed two bugs found by actually running it, not
    just reading it --
      1. Never deleted its own temp .c file or the .o file gcc -c produces.
         Called once per valid file in the whole test suite (pre.py) and
         several times per synthesized program (generate.py), this leaves
         thousands of stray files on disk over a real run.
      2. The validity check required BOTH gcc and clang to report "error"
         before treating a program as invalid. On a machine without clang
         (this sandbox), clang's output is just a shell "not found" message,
         which never contains "error" -- so the AND condition can never be
         satisfied, and the function returns True for every program, valid
         or broken. Confirmed directly: a genuinely broken program (missing
         semicolon, undeclared identifier) came back "valid" before this
         fix. Now falls back to GCC alone when clang doesn't actually run.
         *** If you do have clang installed on your real machine, this
         specific failure mode wouldn't have hit you -- but it's worth
         checking your own gcc/clang setup still behaves as expected, since
         the same silent-always-true failure could happen for other reasons
         (e.g. clang installed but erroring on startup for an unrelated
         reason) and would be very easy not to notice. ***
"""
import re
import os
from subprocess import Popen, PIPE, STDOUT


def remove_comment(text):
    """Strip // and /* */ comments while leaving string/char literals alone."""
    def replacer(match):
        s = match.group(0)
        return " " if s.startswith("/") else s

    pattern = re.compile(
        r'//.*?$|/\*.*?\*/|\'(?:\\.|[^\\\'])*\'|"(?:\\.|[^\\"])*"',
        re.DOTALL | re.MULTILINE,
    )
    return re.sub(pattern, replacer, text)


def verify_correctness(text, filename, mode):
    """Compile `text` with GCC and Clang; True if at least one accepts it
    (or if either hits an internal compiler error, which counts as a find).

    BUG FIX: neither the temp source file nor the .o file gcc's "-c" produces
    was ever deleted. pre.py calls this once per valid file in the whole
    test suite, and generate.py calls it multiple times per synthesized
    program -- over a real run that is thousands of leftover .c/.o files
    accumulating on disk (and, worse, some of them sitting inside
    TESTSUITE_PATH itself, where pre.py's own leftover-cleanup check at the
    top of process_file only catches a few of the possible mode names).
    Both are now removed before returning.
    """
    name, postfix = os.path.splitext(filename)
    temp_filename = f"{name}_{mode}{postfix}"
    object_filename = os.path.basename(name) + f"_{mode}.o"  # gcc -c's default output location: cwd, basename only

    with open(temp_filename, "w", encoding="utf-8") as f:
        f.write(text)

    gcc_command = f"gcc -c -w {temp_filename}"
    gcc_process = Popen(gcc_command, shell=True, stdin=PIPE, stdout=PIPE,
                         stderr=STDOUT, close_fds=True)
    gcc_output = gcc_process.stdout.read().decode("utf-8")
    gcc_process.wait()

    clang_command = f"clang -c -w {temp_filename}"
    clang_ran = True
    try:
        clang_process = Popen(clang_command, shell=True, stdin=PIPE, stdout=PIPE,
                               stderr=STDOUT, close_fds=True)
        clang_output = clang_process.stdout.read().decode("utf-8")
        clang_process.wait()
        if "not found" in clang_output and "clang" in clang_output:
            clang_ran = False  # shell couldn't find the clang binary at all
    except FileNotFoundError:
        clang_output = ""
        clang_ran = False

    # LOGIC BUG FIX: the original required BOTH compilers to report "error"
    # before treating code as invalid ("if 'error' in gcc_output and 'error'
    # in clang_output"). That is a reasonable lenient rule when both
    # compilers really ran -- but when clang is missing (confirmed with gcc
    # here: valid code -> True as expected, but a genuinely broken program
    # ALSO came back True, because clang's output was just a shell
    # "not found" message, which never contains the word "error"), the AND
    # condition can never be satisfied, so this silently returned True for
    # EVERY program, valid or not. Anyone running this on a machine without
    # clang on PATH -- or where clang fails to launch for any other reason --
    # would have gotten a validity check that never actually rejects
    # anything, silently corrupting both the training corpus and every
    # reported pass rate. Falls back to GCC alone when clang didn't run.
    if clang_ran:
        if "internal compiler error" in gcc_output or "internal compiler error" in clang_output:
            result = True
        elif "error" in gcc_output and "error" in clang_output:
            result = False
        else:
            result = True
    else:
        if "internal compiler error" in gcc_output:
            result = True
        elif "error" in gcc_output:
            result = False
        else:
            result = True

    for leftover in (temp_filename, object_filename):
        try:
            os.remove(leftover)
        except FileNotFoundError:
            pass
    return result


def replace_macro(text, filename):
    """Expand #define macros via `gcc -E`, keeping #include lines intact.

    BUG FIX: the original used a fixed temp filename ("temp" + extension) for
    every call. Under multiprocessing.Pool (used by pre.py's
    process_files_parallel), multiple worker processes call this
    concurrently and would all read/write that same fixed filename at once
    -- a race condition producing silently corrupted macro-expansion output
    with no error raised. Fixed by deriving a unique name from the input
    filename and the current process ID.
    """
    headers = re.findall(r"#include .*\n", text)
    text = re.sub(r"#include .*\n", "", text)

    unique_tag = f"{os.path.basename(filename)}_{os.getpid()}"
    temp_file = f"temp_{unique_tag}{os.path.splitext(filename)[1]}"
    out_file = f"temp_{unique_tag}.expanded"

    with open(temp_file, "w", encoding="utf-8") as f:
        f.write(text)

    command = f"gcc -E {temp_file} -o {out_file}"
    process = Popen(command, shell=True, stdin=PIPE, stdout=PIPE, stderr=STDOUT, close_fds=True)
    process.wait()

    with open(out_file, "r", encoding="utf-8") as f:
        text = f.read()

    text = re.sub(r"# \d+ .*\n", "", text)  # strip GCC's line-marker directives

    for header in headers:
        text = header + text

    os.remove(temp_file)
    os.remove(out_file)
    return text


def remove_space(text):
    """Collapse all whitespace runs to single spaces and trim."""
    return re.sub(r"\s+", " ", text).strip()
