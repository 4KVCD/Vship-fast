# Speed and exactness tools for the perf-metrics commits

Test tools only, not part of the library. Each tool links against a build of libvship (`-I <repo>/src`, the
library's import library or shared object).

- `ssimu2bench`, `cvvdpbench`, `butterbench`: `W H ref.yuv dist.yuv frames [-r repeats] [-g threads] [-q]`.
  Inputs are raw 8-bit yuv420p (BT.709, limited range). Without `-q` they first print every frame's scores as
  exact hex floats (cvvdpbench also scores every frame with its distortion map requested and prints a hash of
  the map; butterbench prints a hash of its map), then time `repeats` passes over all frames with `threads`
  threads and print `... fps`. cvvdpbench also takes `-m <display model>`, `-z` (resize to the display) and
  `-pq` (PQ BT.2020 input). With the environment variable `BENCH_PAD` set, the three tools pass the frames with
  padded lines (w+64 bytes for luma, w/2+32 for chroma, copied in row by row), as a caller with padded lines does;
  the scores must be the same as without it.
- `formatsweep ref.mkv dist.mkv [start seconds [device [nocvvdp]]]`: builds 2 frames of 34 input formats (8 to 16-bit and
  float, limited and full range, every chroma subsampling and location, odd sizes, the YUV matrices, the transfer
  functions, crop and resize) from a video FFmpeg reads, for the last 4 from extreme pictures instead, and prints the 3
  metrics' scores as exact hex floats, one line per format. `device` is the GPU's number (0 if not given), and `nocvvdp`
  leaves CVVDP out.
- `bench.ps1 -Tool <bench> -Builds <dir1>,<dir2>,... -Rounds 3 -Threads 1`: paired speed runs (Windows
  PowerShell): it alternates the builds so that drift affects them alike, and prints each build's median fps.
  It expects the clips as `$env:TEMP\vship-bench\tg1080_{ref,dis}.yuv` (1920x1080, 8 frames) and
  `bee4k_{ref,dis}.yuv` (3840x2160, 6 frames).

- `frameidentity ref.mkv dist.mkv frames plain|pinned|pad|grow [start seconds] [gpu]`: every frame's scores of the 3
  metrics as exact hex floats and hashes of the distortion maps, for a pair of videos FFmpeg reads (8 or 10-bit 4:2:0),
  with the frames handed over in each of the ways the library takes them (the file's head says which).
- `compare_shaders.py <old tree> <new tree> [name.spv ...] [--slangc PATH]`: builds both trees' shaders with one slangc
  and says whether the SPIR-V is the same, names and debug info aside.

## Showing that a change leaves the scores as they are

1. A change to a shader's text: `compare_shaders.py`. The same instructions give the same output on every GPU; then the
   committed `.spv` stays. The shaders the Mac compiles with fast math (`keepsFastMath` in `util/metalShaders.hpp`) must
   stay the same, or be checked on a Mac.
2. Everything else: build the library before and after the change, and run `formatsweep` and `frameidentity` with each:
   a 1080p and a 4K pair, all four ways of handing over the frames. Every line must be the same. On Windows the tools
   load the `libvship.dll` beside them, else the first on `PATH`.

Outputs are only comparable between builds run on the same GPU and driver.
