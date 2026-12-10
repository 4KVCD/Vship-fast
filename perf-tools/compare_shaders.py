"""Whether two versions of the shaders compile to the same SPIR-V, names and debug info aside: then they give the same
output on every GPU, and no frame needs to be scored.

usage: compare_shaders.py <old> <new> [name.spv ...] [--slangc PATH]
<old> and <new>: a source tree, whose shaders are built as its Makefile's shaderBuild does, or a folder of .spv files.
Build both with the same slangc: 7 of the committed .spv come from other versions (see the Makefile).
Exit code 1 if one differs or is missing.
"""
import argparse
import concurrent.futures
import os
import shlex
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

# OpSourceContinued, OpSource, OpSourceExtension, OpName, OpMemberName, OpString, OpLine, OpNoLine, OpModuleProcessed
DEBUG_OPCODES = {2, 3, 4, 5, 6, 7, 8, 317, 330}


def build(tree: Path, names: list[str], slangc: str, folder: Path) -> None:
    """Builds the tree's shaders (or those named) into folder, as the lines of its Makefile say."""
    commands = []
    for line in (tree / "Makefile").read_text(encoding="utf-8").splitlines():
        if not line.strip().startswith("slangc "):
            continue
        arguments = shlex.split(line)[1:]
        output = arguments.index("-o") + 1
        name = Path(arguments[output]).name
        if not names or name in names:
            arguments[output] = str(folder / name)
            commands.append([slangc, *arguments])
    with concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:
        for done in pool.map(lambda command: subprocess.run(command, cwd=tree, capture_output=True, text=True, check=False), commands):
            if done.returncode != 0:
                sys.exit(done.stdout + done.stderr)


def instructions(spirv: bytes) -> list[int]:
    """The module's words without the instructions that only name things or say where they come from."""
    words = struct.unpack(f"<{len(spirv) // 4}I", spirv)
    kept, at = list(words[:5]), 5
    while at < len(words):
        count, opcode = words[at] >> 16, words[at] & 0xFFFF
        if count == 0:
            raise ValueError("not SPIR-V")
        if opcode not in DEBUG_OPCODES:
            kept.extend(words[at:at + count])
        at += count
    return kept


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("names", nargs="*", metavar="name.spv")
    parser.add_argument("--slangc", default="slangc")
    arguments = parser.parse_args()

    with tempfile.TemporaryDirectory() as temporary:
        folders = []
        for side in ("old", "new"):
            folder = getattr(arguments, side)
            if (folder / "Makefile").exists():
                built = Path(temporary) / side
                built.mkdir()
                build(folder, arguments.names, arguments.slangc, built)
                folder = built
            folders.append(folder)
        old, new = folders
        differ = 0
        names = arguments.names or sorted({file.name for folder in folders for file in folder.glob("*.spv")})
        for name in names:
            if not (old / name).exists() or not (new / name).exists():
                verdict = "MISSING"
            elif (old / name).read_bytes() == (new / name).read_bytes():
                verdict = "same bytes"
            elif instructions((old / name).read_bytes()) == instructions((new / name).read_bytes()):
                verdict = "same instructions"
            else:
                verdict = "DIFFERS"
            differ += verdict.isupper()
            print(f"{verdict:18}{name}")
    print(f"{len(names)} shaders, {differ} differ or are missing")
    sys.exit(1 if differ or not names else 0)


if __name__ == "__main__":
    main()
