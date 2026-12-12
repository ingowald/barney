# Vulkan backend, and how to keep it in sync

The `vulkan` backend runs barney through [vulkanite](https://github.com/vulkanite/vulkanite),
with all device code written in [slang](https://shader-slang.org). It is
developed on branch `iw/vulkan`, which branched off `iw/kill-multi-rtc`.

To build it you need the slang compiler (`slangc`; developed with version
2026.1.1), the Vulkan SDK, cmake 4.0 or newer (vulkanite requires that), and
the submodules:

```sh
git submodule update --init --recursive
cmake -S . -B build && cmake --build build --parallel
```

On this branch `BARNEY_BACKEND_VULKAN` is the only backend that is on by
default; turn on others explicitly.

Also on this branch, the ANARI library that apps load is called **`barney_vkn`**
(`ANARI_LIBRARY=barney_vkn`, file `libanari_library_barney_vkn.so`) instead of
`barney`, so that it can be installed next to a regular barney. That name is
set by the cmake variable `BARNEY_ANARI_LIBRARY_NAME`. All C++ namespaces start
with it, too (`BARNEY_NS` is `barney_vkn_vulkan`, `BARNEY_LIBRARY_NAME` is
`barney_vkn`), so that one app can load both. So never write `barney::` or
`barney_vulkan::` in code; use those macros. The single-backend
libraries keep their names (`barney_vulkan`, `barney_optix`, ...).

All other backends compile the same `.cu`/`.h` files. Slang cannot do that, so
**this backend has its own copy of all device code**, in `barney/native/slang/`.
Any change to device code on `iw/kill-multi-rtc` therefore has to be ported by
hand. This document is the guide for doing that.

## Sync state

| | |
|---|---|
| Upstream branch | `iw/kill-multi-rtc` |
| **Last upstream commit that is ported** | `0100cb9c` ("Merge branch 'iw/kill-multi-rtc'...") |

Update the commit above whenever newer upstream changes have been ported. It is
the starting point for the next port.

## Which vulkanite this uses

Vulkanite is a submodule, so the commit that git has for `submodules/vulkanite`
is always the one that belongs to this version of barney:

| | |
|---|---|
| Repository | https://github.com/vulkanite/vulkanite |
| **Branch** | **`iw/barney`** |
| **Commit** | `2a6afb9` (merge of `fix/launch-compute-prime` and `iw/device-local-buffers`) |
| Version | 0.8.0 (that is also what `main` calls itself, so the number does not tell them apart) |
| Based on | `main` at `4e0a320` |

**`iw/barney` is the one vulkanite branch that barney uses.** Every change to
vulkanite that barney needs goes onto that branch (directly, or by merging a
topic branch into it), and the submodule always points at a commit on it. Do
not point the submodule at any other vulkanite branch. When several machines
or people work on this backend, each of them pushes their vulkanite changes to
`iw/barney`, and pulls it before changing vulkanite.

What barney needs from that branch that is not in `main`:

- From `iw/device-local-buffers`: `vknDeviceBufferCreate()` creates buffers in
  device memory. In `main` these are in system memory, which makes rendering
  up to 95x slower, and launches so slow that the driver can abort them. On AMD
  (amdgpu/RADV) that happens even when the GPU is not shared: acceleration
  structure builds of scenes with a few million triangles, and the macro cell
  build of large unstructured meshes, take longer than the kernel driver's GPU
  hang timeout, which resets the GPU ("device lost").
- From `iw/device-local-buffers`: `vknHostPinnedBufferCreate()`, for reading
  results back to the host.
- From `fix/launch-compute-prime`: compute kernels have their own pipeline
  layout and descriptors. In `main` (and in `iw/device-local-buffers` alone)
  each new compute kernel destroys the descriptor set layout that all earlier
  ones still use, which the validation layer reports for every launch
  (`VUID-vkCmdBindPipeline-pipeline-parameter`, `VUID-vkFreeDescriptorSets-*`).
  That is undefined behavior, even though the images it renders are right.

Once all of that got merged into `main`, change the submodule to `main`.

`BARNEY_USE_SYSTEM_VULKANITE=ON` uses an installed vulkanite instead, for
developing vulkanite itself. That has to be one with the changes above; cmake
checks for that.

To change vulkanite: commit to (or merge into) `iw/barney` in the vulkanite
repository and push that, then in barney

```sh
git submodule update --remote submodules/vulkanite   # latest of its branch
git add submodules/vulkanite
```

**Any commit that changes `submodules/vulkanite` (or its branch in
`.gitmodules`) must also update the table above**, and the list below it.
Compare to `git submodule status submodules/vulkanite` if in doubt.

## Porting new upstream changes

### 1. Merge, and see what changed

```sh
SYNC=0100cb9c      # from the table above
git fetch origin
git log --oneline $SYNC..origin/iw/kill-multi-rtc
git merge origin/iw/kill-multi-rtc
```

Host code (`.cpp`, `commit()`, `build()`, `getDD()`, parameter handling, the
ANARI layer, ...) is shared, so that comes in with the merge. What is left is
the device code:

```sh
git diff $SYNC..origin/iw/kill-multi-rtc -- barney/native barney/rtcore
```

### 2. Port each changed piece of device code

Look up each changed file in the [file map](#file-map), and make the same change
in its slang counterpart. What to look for:

| Upstream change | What to do |
|---|---|
| Logic in a device function | Change the slang function of the same or similar name |
| Member added, removed, or moved in a struct the device reads (`DD`s, `Ray`, `PathState`, `HitIDs`, tiles, `OptixGlobals`, ...) | Change the slang struct **and** `layouts.inl`; see [memory layout](#memory-layout) |
| New, removed, or re-ordered arguments of a `__rtc_global` kernel | Change its `RTC_KERNEL_ARGS(name)` struct. **Nothing checks this automatically** |
| New `__rtc_global` kernel | Add an `RTC_KERNEL` of the *same name*; see [kernels](#compute-kernels) |
| New geometry or volume type (`RTC_EXPORT_USER_GEOM`) | See [ray tracing programs](#ray-tracing-programs) |
| New enum value that the device uses | Change the matching constant in slang; these are marked `MUST match` |
| New `.dev.cu` file | Add to `BARNEY_SLANG_IMPLEMENTED_DEV_SOURCES` in `sources.cmake` once ported |
| New function in the `rtc::` host interface of other backends | Implement it in `barney/rtcore/vulkan/` |
| New `#if BARNEY_RTC_...` in shared code | Decide which branch vulkan needs. Vulkan is *not* the CPU backend: pointers from `rtc->allocMem` are device addresses, and cannot be dereferenced on the host |
| cuBQL submodule update | `cubql.slang.h` has copies of cuBQL's node layouts and traversal |
| NanoVDB update | `nanovdb.slang.h` has copies of some constants from `PNanoVDB.h` |

### 3. Check

What gets caught automatically, and what does not:

| Mistake | Caught by |
|---|---|
| Struct layout differs, for structs in `layouts.inl` | `vulkan_layouts` test |
| `.dev.cu` file without slang version | cmake warning |
| Kernel or geometry type without slang version | exception the first time it is used ("there is no slang implementation of ...") |
| Missing `rtc::` host function | compile or link error |
| Kernel arguments that do not match | **nothing** (garbage, or "device lost") |
| Changed logic that was not ported | **nothing**, other than comparing images |

So always do both of these:

```sh
cmake -S . -B _out/vulkan \
  -DBARNEY_BACKEND_VULKAN=ON \
  -DBARNEY_BACKEND_OPTIX=ON -DBARNEY_BACKEND_CPU=ON \
  -DBARNEY_BUILD_VULKAN_LAYOUT_TESTS=ON
cmake --build _out/vulkan --parallel
ctest --test-dir _out/vulkan -R vulkan_layouts --output-on-failure
```

The `.cu` based tests in `tests/` are not used for this backend, so ignore those,
and any changes to them. Then render the same scenes with the ANARI libraries `barney_vulkan` and
`barney_optix` (or `barney_cpu`), and compare frame channels. Cover whatever the
port touched, and make sure that it really is visible in the image. What to
expect after averaging 64 frames:

- `channel.depth`, `channel.primitiveId`, `channel.objectId`, and
  `channel.instanceId`: the same, other than for a few pixels at silhouettes
  (about 0.02%), and wherever hits are random, such as at the fringes of a
  volume (up to about 0.3%). Any more than that is a bug.
- Mean color: within about 0.2%. All backends use the same random number
  generator, but individual pixels still differ by noise, because rounding and
  order of traversal differ. Comparing OptiX to CPU shows how much noise to
  expect.

For real scenes run the `tbench-barney` benchmark suite. This needs `hsOffline`
from hayStack's `main` branch (older ones do not have `--measure-frames`):

```sh
LD_LIBRARY_PATH=<barney build dir>:$LD_LIBRARY_PATH \
  ./tbench.py -g default -d barney_vulkan,barney_optix \
  -o <output dir> -D HAYSTACK=<hayStack build dir>/hsOffline
```

"ok" in there only means that the program did not fail, so do look at the
images. OptiX and CUDA denoise, vulkan does not, and that can hide real
differences: to compare the images, run the commands again with
`-spp 256 --no-denoise`. All 21 tests of the `default` group are then within
0.2% of OptiX in mean color. The gold images of scenes with environment maps
show that map in the background, and the one of `vmd-ribo` has transparent
surfaces; the current images do not, on any backend.

### 4. Update the sync commit

...in the table at the top, in the same commit as the port.

## File map

Paths on the left are relative to `barney/native/`, those on the right to
`barney/native/slang/`. Files ending in `.slang` get compiled into one SPIR-V
module each (see `sources.cmake`); `.slang.h` files get included by those.

| C++ | slang |
|---|---|
| `common/{math,random,half,barney-common}.h` | `math.slang.h` |
| `render/{Ray,HitIDs,RayQueue}.h`, `PathState` | `ray.slang.h` |
| `render/{ShadingInteraction,AdjustNormalForView}.h`, `packedBSDF/*.h` | `bsdf.slang.h` |
| `render/{HitAttributes,GeometryAttributes,TypedRead,Sampler}.h`, `material/*.h` | `material.slang.h` |
| `light/*.h`, `render/{DeviceWorld,Renderer}.h`, `struct OptixGlobals` | `world.slang.h` |
| `render/Bounce.h` | `bounce.slang.h` |
| `kernels/generateRays.cu` | `generateRays.slang` |
| `kernels/shadeRays.cu` | `shadeRays.slang` |
| `kernels/traceRays.dev.cu` | `traceRays.slang` |
| `Camera.h`, tile structs in `fb/TiledFB.h` | `frame.slang.h` |
| `fb/{TiledFB,FrameBuffer}.cu` | `frameBuffer.slang` |
| `light/EnvMap.cu` | `envMap.slang` |
| `render/OptixGlobals.h` (functions), device code in `geometry/Geometry.h` | `trace.slang.h` |
| `DD`s in `geometry/{Triangles,Spheres,Cylinders,Capsules,Cones}.h` | `geometries.slang.h` |
| `geometry/Triangles.dev.cu` | `triangles.slang` |
| `geometry/{Spheres,Cylinders,Capsules,Cones}.dev.cu` | `{spheres,cylinders,capsules,cones}.slang`; what they share is in `userGeom.slang.h` |
| `volume/{MCGrid,TransferFunction,PrincipledVolume,Volume,DDA}.h`, `geometry/IsoSurface.h`, `DD`s in `volume/MCAccelerator.h` | `volume.slang.h` |
| Programs in `volume/MCAccelerator.h`, `Woodcock` in `volume/Volume.h` | `mcAccel.slang.h` |
| `volume/MCGrid.cuh` | `mcGrid.slang.h` |
| Kernels in `volume/{MCGrid,StructuredData}.cu` | `mcGrid.slang` |
| `volume/StructuredData.{h,dev.cu}` | `structuredData.slang.h`, `structuredData.slang` |
| `volume/NanoVDB.{h,dev.cu}` | `nanovdb.slang.h`, `nanovdbMC.slang` |
| Kernels in `volume/NanoVDB.cu`, `scalarRange` in `volume/NanoVDBHelpers.h` | `nanovdbMCs.slang` |
| `umesh/common/ElementIntersection.h` | `elements.slang.h` |
| `umesh/common/UMeshField.h`, `umesh/mc/UMeshCuBQLSampler.h` | `umesh.slang.h` |
| Kernels in `umesh/common/UMeshField.cu` | `umeshField.slang` |
| `umesh/mc/UMeshMC.dev.cu` | `umeshMC.slang` |
| `amr/{BlockStructuredField,BlockStructuredCuBQLSampler}.h` | `blockStructured.slang.h` |
| Kernels in `amr/BlockStructuredField.cu` | `blockStructuredField.slang` |
| `amr/BlockStructuredMC.dev.cu` | `blockStructuredMC.slang` |
| `cuBQL/bvh.h`, `cuBQL/traversal/fixedBoxQuery.h` (submodule) | `cubql.slang.h` |

`barney/rtcore/vulkan/` is the implementation of the `rtc::` interface. Its
`slang/` directory has what device code gets from rtcore: kernel and program
macros, atomics, and textures.

### Status

| Feature | State |
|---|---|
| Triangles, spheres, cylinders, capsules, cones, instances | matches OptiX and CPU |
| Matte and physically based materials, samplers | matches OptiX and CPU |
| Ambient, directional, point, spot, ring, quad, and HDRI lights | ported; scenes with several of these match OptiX and CPU |
| Perspective, orthographic, omnidirectional camera; cut plane | matches OptiX and CPU |
| Structured volumes and iso-surfaces; principled volumes; multi-scattering | matches OptiX and CPU |
| Unstructured meshes (hexes, tets, wedges, pyramids; vertex and cell data), and iso-surfaces in those | matches OptiX and CPU |
| AMR, and iso-surfaces in AMR | matches OptiX. Does not work on CPU, see below |
| NanoVDB (float, Fp4, Fp8, Fp16, FpN) | matches OptiX and CPU. No iso-surfaces on any backend |
| MPI (`fb/DistFB.cu`, `globalTrace/{TwoStage,All2all}.cu`) | not ported |
| Denoising | not available |

`TwoStage.cu` and `All2all.cu` both have kernels called `buildHitsOnly`,
`buildStagedRayQueue`, `createRayOnly`, `initHitIDs`, and `reduceHitIDs`. Those
have to get unique names before either can be ported.

### Shared files that this backend had to change

These are where to expect merge conflicts:

- `.gitmodules`, `CMakeLists.txt`, `barney/barneyConfig.h.in`,
  `barney/native/CMakeLists.txt`, `barney/anari/MultiDeviceLibrary.cpp`: the new
  backend, its test, and the vulkanite submodule
- `umesh/mc/UMeshCuBQLSampler.cu`, `amr/BlockStructuredCuBQLSampler.cu`: build
  the BVH through `rtc::buildCuBQL`
- `umesh/common/UMeshField.cu`, `amr/BlockStructuredField.cu`: both had a kernel
  called `computeWorldBounds`; these are now `umeshComputeWorldBounds` and
  `BSField_computeWorldBounds`

Three things to think about before merging `iw/vulkan` into any other branch:

- The default backend: this branch turns off OptiX, and turns on vulkan.
- The name of the ANARI library: this branch calls it `barney_vkn`, see
  `BARNEY_ANARI_LIBRARY_NAME`. Some tests load it by that name.
- The github workflows do not install the slang compiler, so they turn vulkan
  off, and explicitly turn on the backends that they are meant to build. This
  means that nothing builds the vulkan backend automatically. The workflows only
  run for `main`.

`barney/anari/json/vulkan/` is a copy of `json/cpu/`, minus everything related
to denoising. If upstream changes those files for the other backends, do the
same for vulkan, then build with `-DBARNEY_AUTO_GENERATE_QUERIES=ON`, and copy
the `generated_queries.{h,cpp}` that this writes into the build directory to
`barney/anari/pre_generated_queries/vulkan/`.

## How it works

### Memory layout

Structs get written by C++, and read by slang, so both have to agree on every
offset. Modules get compiled with `-fvk-use-c-layout`, which does that, with one
exception: **slang does not count padding at the end of a struct as part of that
struct**. If that struct is a member of another one, then slang places the next
member into that padding, where C++ does not. So:

- Any shared struct whose C++ version has padding at its end needs an explicit
  `_pad` member in slang.
- Any shared struct, and members after which something could shift, go into
  `layouts.inl`. That list is used by both the slang kernel `_layoutCheck` and
  `tests/vulkan_layouts.cpp`.

C++ `bool` is `uint8_t` in slang. Slang has no unions: BSDF data is an array of
words, and material parameters are an array indexed by constants such as
`PBR_baseColor`.

### Compute kernels

`__rtc_launch(rtc,kernel,...)` launches the slang entry point that has *the same
name as the C++ function*, so names have to be unique across all of barney.
Arguments get packed as if they were members of a C struct:

```hlsl
RTC_KERNEL_ARGS(mapMCs) { MajorantsGrid mcGrid; TransferFunction xf; };
RTC_KERNEL(mapMCs)
{
  RTC_KERNEL_BEGIN(mapMCs);
  const int ix = int(ci.getLaunchIndex().x);
  ...
}
```

`RTC_DEVICE_CODE` is never set for this backend, so C++ kernels have empty
bodies.

For template kernels the namespace gets dropped, and template arguments get
appended: `NanoVDBData_computeMCs<nanovdb::Fp4>` becomes
`NanoVDBData_computeMCs_Fp4`.

### Ray tracing programs

For a geometry type `Foo`, the host looks for the entry points `Foo_bounds`,
`Foo_intersect`, `Foo_anyHit`, and `Foo_closestHit`. The latter two are optional.
Use `RTC_EXPORT_BOUNDS` and `RTC_EXPORT_INTERSECT`; see `cylinders.slang` for a
simple example. For a volume, implement `ISampler`, and use `EXPORT_MC_VOLUME`
and `EXPORT_MC_ISOSURFACE`; see `structuredData.slang`.

There is no ray payload. The current ray is `getRay()`, which finds it through
the launch index. As on all other backends, intersection programs fill in the
ray's hit right when they report it; use `commitHit()` for that, and only once
the hit is known to be accepted.

### Things to know when writing slang for barney

- Every entry point has to call `rtcEnableInfAndNan()`; the `RTC_...` macros do
  that. Without it NVIDIA's driver assumes that there are no infinities, and
  expressions like `BARNEY_INF*(1.f-eps)` become undefined.
- Vulkan does not allow infinite rays. `traceRays.slang` clamps ray lengths to
  1e30, and skips rays that are not finite.
- Draw random numbers in the same order as the C++ code does; where C++ calls
  `rng()` several times in one expression, that is left to right.
- **Never use `%` on numbers that can be negative.** In C++ that is well defined;
  in SPIR-V it is not, and NVIDIA's driver returns garbage unless the divisor is
  a power of two. See `rtc_texelIndex()`.
- Pointers to null are `nullptr`, 64-bit literals need a `ULL` suffix, and `in`
  and `out` are reserved words.
- Slang 2026.1.1 crashes when indexing an `int[3]` member of a struct; use
  `vec3i`.
- There is no recursion. See `umeshRasterCells` for how to get around that.
- Large `static const` tables are dangerous: the optimizer makes a copy for each
  use. See `PNANOVDB_GRID_TYPE_GET` in `nanovdb.slang.h`, which was 18MB of
  SPIR-V before replacing such a table.

### Host side

- There can be only one vulkanite context per process, and all `rtc::Device`s
  share that (`VulkanContext`).
- Textures are done in software (`texture.slang.h`), with CUDA's rules for
  addressing and filtering. Vulkanite does not have 3D textures, or textures in
  compute kernels.
- cuBQL has no vulkan builder, so BVHs get built on the host and then uploaded
  (`cuBQLBuilder.h`). Its host builder throws "not yet implemented" for the wide
  BVHs that AMR uses, so we build a binary one and collapse that. The CPU
  backend calls that same host builder, which is why AMR fails there.
- Vulkanite cannot free acceleration structures, geometries, geometry types, or
  kernels, so `Group` and `VulkanContext` recycle those.

### Performance

Milliseconds per frame for some of the `tbench-barney` tests, in `full` mode
(mostly 1600x1200), on a RTX 4070 laptop GPU with 8GB, as of December 2026.
OptiX is with its denoiser off, because vulkan does not have one:

| Test | What is in it | Vulkan | OptiX |
|---|---|---|---|
| `bmw` | triangles | 38 | 31 |
| `morgan-bistro` | triangles, many textures | 107 | 102 |
| `ls` | instances, textures with alpha | 147 | 128 |
| `dlaf-1m` | spheres | 44 | 33 |
| `vasculature` | capsules | 79 | 109 |
| `jets` | unstructured mesh | 177 | 371 |
| `scivis` | unstructured mesh | 367 | 603 |
| `chest_ct` | structured volume, 256x256x112 float | 313 | 111 |
| `magnetic` | structured volume, 512x512x512 float | 371 | 139 |
| `kingsnake` | structured volume, 1024x1024x795 uint8 | 684 | 183 |

Structured volumes are the one thing that is a lot slower than in OptiX. These
are 3D textures, which we have to filter in software.

Add to that 3 to 4 seconds for the very first frame, while the driver compiles
the ray tracing pipeline. The driver caches the result on disk.

Buffers are in device memory that the host can map. Having the host write to
those is fine, but reading from them is extremely slow (several seconds for a
2048x2048 frame). `VulkanContext::copy()` therefore has the device copy to a
host pinned staging buffer first. Do not read from `vknBufferMap()` directly.

Without resizable BAR there is only 256MB of such memory, and everything beyond
that goes into system memory, which is slow. Getting around that would require
vulkanite to upload through staging buffers, too.

## Intentional differences

As of `8ec86bf8` there were several bugs in the C++ device code that the slang
code did not have. These are now fixed in the C++ code on this branch, **but not
on `iw/kill-multi-rtc`**:

| C++ | What was wrong |
|---|---|
| `Spheres.dev.cu` | Overwrote the instance ID in the ID buffer with `world.rank`, so all spheres had instance ID 0 |
| `Spheres.dev.cu` | Wrote the hit position to `ray.P` before testing cut plane and opacity, so a rejected sphere could corrupt an earlier hit |
| `Spheres.dev.cu` | Transformed normals like vectors, which is wrong for instances with non-uniform scale (`45711473` had fixed that, but `42c87233` brought it back). Slang had this, too |
| `Cylinders.dev.cu`, `Cones.dev.cu` | Modified ray and ID buffer before testing the cut plane, so a primitive that was cut away could corrupt an earlier hit |
| `Cylinders.dev.cu` | For rays that start inside: never used the normal of the cap, and moved the hit point outside the cylinder, so that light leaked in. Slang had this, too |
| `Cones.dev.cu` | Lower bound of the second end used the first end's radius, which cut off cones that get wider |
| `TransferFunction.h` | Read `values[-1]` if there was only one value |

If these get fixed differently on `iw/kill-multi-rtc`, then expect merge
conflicts in those files, and change slang to match.

What still differs on purpose: `NanoVDBDataSampler::sample()` in C++ repeats the
world-to-index transform in double precision if it overflows; slang does not,
and clamps to the bounds of the grid.
