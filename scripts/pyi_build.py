"""AdaptiveEye PyInstaller build wrapper.

Includes an in-memory fix for CPython 3.10.0's stdlib `dis._unpack_opargs` bug
(bpo-45757, fixed in Python 3.10.1+), where `extended_arg` was not reset on
no-argument opcodes — causing PyInstaller to crash with:
    IndexError: tuple index out of range (in PIL.Image)
"""

import dis
import sys


def _patch_python310_dis() -> None:
    """Apply the upstream CPython 3.10.1 fix to dis._unpack_opargs in memory."""
    if sys.version_info[:3] != (3, 10, 0):
        return

    def _fixed_unpack_opargs(code):
        extended_arg = 0
        have_arg = dis.HAVE_ARGUMENT
        ext_arg = dis.EXTENDED_ARG
        for i in range(0, len(code), 2):
            op = code[i]
            if op >= have_arg:
                arg = code[i + 1] | extended_arg
                extended_arg = (arg << 8) if op == ext_arg else 0
            else:
                arg = None
                extended_arg = 0
            yield (i, op, arg)

    dis._unpack_opargs = _fixed_unpack_opargs


def main() -> None:
    _patch_python310_dis()
    from PyInstaller.__main__ import run as pyi_run

    pyi_run(
        [
            "--noconfirm",
            "--onedir",
            "--windowed",
            "--name",
            "AdaptiveEye",
            "--add-data",
            "config;config",
            "--add-data",
            "models;models",
            "--collect-data",
            "mediapipe",
            "--collect-submodules",
            "app",
            "main.py",
        ]
    )


if __name__ == "__main__":
    main()
