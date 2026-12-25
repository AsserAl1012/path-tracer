# Path Tracer

A CPU path tracer in C++, built step by step to learn two things:

1. How light can be simulated to make realistic images.
2. How to make C++ code really fast, and how to prove it with measurements.

![Three matte balls and a glowing lamp](docs/step-1.png)

## Rules

- Write the simple version first, then make it fast.
- Measure before and after every optimization. No guessing.
- Keep the code small.

## Build and run

You need CMake and a C++20 compiler.

```
cmake -S . -B build
cmake --build build --config Release
build\Release\path_tracer.exe 64
```

The number is how many light paths to trace per pixel. More paths take longer but give less noise.
The picture is saved as `render.bmp` in the folder you run it from.

## Speed log

Measured on an Intel i7-10750H, 800x450, 64 samples per pixel. Middle result of 5 runs.

| Step | What changed | Time | Million rays/s | Speedup |
|---|---|---|---|---|
| 1 | Simple version, one thread, 5 spheres | 2.528 s | 18.17 | 1.0x |

## Plan

- [x] 1. Spheres with matte surfaces and a lamp
- [ ] 2. Load 3D models made of triangles (the Stanford bunny)
- [ ] 3. BVH: a tree of boxes that skips most triangles
- [ ] 4. Threads: use all CPU cores
- [ ] 5. AVX2: test 8 boxes or triangles at once
- [ ] 6. Glass and metal
- [ ] 7. Live window with a moving camera
