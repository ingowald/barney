// Headless barney benchmark: renders the shared procedural "blobs" scene via
// ANARI with a chosen barney backend library (barney_cuda / barney_optix).
//
// usage: barney_bench <anariLibrary> [W H frames spp gridX gridY tessU tessV out.ppm]
#include <anari/anari_cpp.hpp>
#include <anari/anari_cpp/ext/std.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "scene.h"
#include "nasa.h"
#ifdef TCRT_MPI
// data-parallel mode: each MPI rank owns a contiguous slice of the mesh
// triangles (one barney data group per rank); rank 0 reports and writes.
# include <mpi.h>
#endif
static int g_rank = 0, g_size = 1;

using float3 = std::array<float, 3>;
using uint3 = std::array<uint32_t, 3>;
using uint2 = std::array<uint32_t, 2>;

static void statusFunc(const void *, ANARIDevice, ANARIObject, ANARIDataType,
                       ANARIStatusSeverity severity, ANARIStatusCode,
                       const char *message)
{
  if (severity <= ANARI_SEVERITY_WARNING) fprintf(stderr, "[ANARI] %s\n", message);
}

int main(int argc, char **argv)
{
#ifdef TCRT_MPI
  { int prov; MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &prov); }
  MPI_Comm_rank(MPI_COMM_WORLD, &g_rank);
  MPI_Comm_size(MPI_COMM_WORLD, &g_size);
  if (g_rank != 0) freopen("/dev/null", "w", stdout);
#endif
  const char *libName = argc > 1 ? argv[1] : "barney_cuda";
  const int W = argc > 2 ? atoi(argv[2]) : 1920;
  const int H = argc > 3 ? atoi(argv[3]) : 1080;
  const int frames = argc > 4 ? atoi(argv[4]) : 50;
  const int spp = argc > 5 ? atoi(argv[5]) : 1;
  const int gx = argc > 6 ? atoi(argv[6]) : 4;
  const int gy = argc > 7 ? atoi(argv[7]) : 4;
  const int tu = argc > 8 ? atoi(argv[8]) : 512;
  const int tv = argc > 9 ? atoi(argv[9]) : 256;
  const char *outFile = argc > 10 ? argv[10] : nullptr;

  // TCRT_SCENE: blobs (default) | spheres | mixed | alpha | tubes | zoo | nasa
  std::string sceneName = getenv("TCRT_SCENE") ? getenv("TCRT_SCENE") : "blobs";
  // "<scene>+cut": same scene with a renderer cut plane (x > -1 kept)
  const bool withCut = sceneName.size() > 4 && sceneName.substr(sceneName.size() - 4) == "+cut";
  const std::string fullSceneName = sceneName;
  if (withCut) sceneName = sceneName.substr(0, sceneName.size() - 4);
  const bool alphaMesh = sceneName == "alpha" || sceneName == "alphamix";
  const bool isZoo = sceneName == "zoo";
  const int numSpheres = getenv("TCRT_SPHERES") ? atoi(getenv("TCRT_SPHERES")) : (isZoo ? 500000 : 2000000);
  const int numSticks = 300000; // per tube type (cylinder, cone, curve)
  const bool wantVolume = sceneName == "volume" || sceneName == "volmix";
  // nasavol: capsule surface + the AMR Mach field (TCRT_NASA_AMR, perf/data/nasa_amr.py)
  const bool nasaVol = sceneName == "nasavol";
  const bool wantMesh = sceneName != "spheres" && sceneName != "tubes" && sceneName != "volume";
  const bool wantSpheres = sceneName == "spheres" || sceneName == "mixed" || sceneName == "alphamix" || isZoo;
  const bool wantTubes = sceneName == "tubes" || isZoo;
  // "instances": a 2x2-blob mesh instanced 3x3 with rotations and scales
  const bool wantInstances = sceneName == "instances";
  tcrt_scene::Mesh mesh;
  tcrt_scene::Mesh ground;
  if (wantInstances) {
    // blobs only in the instanced mesh; one shared ground plane outside
    // (per-instance ground quads would overlap coplanar and z-fight)
    mesh = tcrt_scene::makeBlobs(2, 2, tu, tv);
    const size_t nv = mesh.vertices.size() - 4;
    ground.vertices.assign(mesh.vertices.begin() + nv, mesh.vertices.end());
    for (auto &v : ground.vertices) { v.x *= 2.6f; v.z *= 2.6f; }
    ground.indices = {{0, 2, 1}, {0, 3, 2}};
    mesh.vertices.resize(nv);
    mesh.indices.resize(mesh.indices.size() - 2);
  }
  else if (nasaVol) {
    const char *vtp = getenv("TCRT_NASA_VTP");
    if (!vtp || !tcrt_scene::loadVtpTriangles(vtp, mesh)) { fprintf(stderr, "nasavol: set TCRT_NASA_VTP\n"); return 1; }
    // optional: the isosurfaces too (surface + volume in one frame)
    if (const char *tri = getenv("TCRT_NASA_TRI"); tri && *tri)
      if (!tcrt_scene::loadTriSoup(tri, mesh, getenv("TCRT_NASA_MAXTRIS") ? strtoull(getenv("TCRT_NASA_MAXTRIS"), nullptr, 10) : 0)) return 1;
  }
  else if (sceneName == "nasa") {
    // NASA LAVA capsule: surface (.vtp) + Mach isosurfaces from the AMR volume
    // (perf/data/nasa_iso.py); TCRT_NASA_MAXTRIS keeps an even subset
    const char *vtp = getenv("TCRT_NASA_VTP"), *tri = getenv("TCRT_NASA_TRI");
    if (!vtp || !tri) { fprintf(stderr, "nasa scene: set TCRT_NASA_VTP and TCRT_NASA_TRI\n"); return 1; }
    const size_t maxTris = getenv("TCRT_NASA_MAXTRIS") ? strtoull(getenv("TCRT_NASA_MAXTRIS"), nullptr, 10) : 0;
    if (!tcrt_scene::loadVtpTriangles(vtp, mesh) || !tcrt_scene::loadTriSoup(tri, mesh, maxTris)) return 1;
  }
  else if (wantMesh) mesh = tcrt_scene::makeBlobs(gx, gy, tu, tv);
  else mesh = tcrt_scene::makeBlobs(1, 1, 4, 4); // keep the ground plane
  std::vector<float3> spherePos;
  if (wantSpheres) spherePos = tcrt_scene::makeParticles<float3>(numSpheres, gx, gy);
  // sticks: segment endpoints around particle positions, 3 sets (cyl/cone/curve)
  std::vector<float3> stickPos[3];
  if (wantTubes) {
    auto centers = tcrt_scene::makeParticles<float3>(3 * numSticks, gx, gy);
    uint32_t st = 12345u;
    auto rnd = [&]() { st ^= st << 13; st ^= st >> 17; st ^= st << 5; return (st & 0xffffff) / 16777216.f - 0.5f; };
    for (int k = 0; k < 3; k++)
      for (int i = 0; i < numSticks; i++) {
        float3 c = centers[k * numSticks + i];
        float3 d{rnd(), rnd(), rnd()};
        const float l = 0.06f / std::max(1e-3f, sqrtf(d[0]*d[0] + d[1]*d[1] + d[2]*d[2]));
        stickPos[k].push_back(float3{c[0] - l*d[0], c[1] - l*d[1], c[2] - l*d[2]});
        stickPos[k].push_back(float3{c[0] + l*d[0], c[1] + l*d[1], c[2] + l*d[2]});
      }
  }
  auto cam = wantInstances ? tcrt_scene::defaultCamera(9, 9) : tcrt_scene::defaultCamera(gx, gy);
  if (sceneName == "nasa" || nasaVol) cam = tcrt_scene::nasaCamera();
  // precision stress tests: TCRT_ZOOM pulls the camera back by F with a
  // correspondingly narrower FOV (same framing, rays from far away);
  // TCRT_OFFSET translates scene and camera to large coordinates
  if (getenv("TCRT_ZOOM")) {
    const float F = atof(getenv("TCRT_ZOOM"));
    cam.pos = {cam.at.x + F * (cam.pos.x - cam.at.x), cam.at.y + F * (cam.pos.y - cam.at.y),
               cam.at.z + F * (cam.pos.z - cam.at.z)};
    cam.fovy_deg = 2.f * atanf(tanf(0.5f * cam.fovy_deg * 3.14159265f / 180.f) / F) * 180.f / 3.14159265f;
  }
  if (getenv("TCRT_OFFSET")) {
    const float O = atof(getenv("TCRT_OFFSET"));
    for (auto &v : mesh.vertices) { v.x += O; v.y += O; v.z += O; }
    cam.pos = {cam.pos.x + O, cam.pos.y + O, cam.pos.z + O};
    cam.at = {cam.at.x + O, cam.at.y + O, cam.at.z + O};
  }
  const size_t totalTris = mesh.indices.size();
  if (g_size > 1) { // keep this rank's slice of the triangles
    const size_t n = mesh.indices.size();
    // TCRT_SPLIT=interleave:<chunk>: rank r keeps triangle chunks r, r+N, ...
    // (spatially spread data per rank: balances trace cost across ranks);
    // default: one contiguous slice per rank
    const char *split = getenv("TCRT_SPLIT");
    if (split && !strncmp(split, "interleave:", 11)) {
      const size_t chunk = std::max<size_t>(1, strtoull(split + 11, nullptr, 10));
      std::vector<decltype(mesh.indices)::value_type> mine;
      for (size_t c = 0; c * chunk < n; c++)
        if ((int)(c % g_size) == g_rank)
          mine.insert(mine.end(), mesh.indices.begin() + c * chunk,
                      mesh.indices.begin() + std::min(n, (c + 1) * chunk));
      mesh.indices.swap(mine);
      fprintf(stderr, "rank %d/%d: %zu triangles, interleaved chunks of %zu\n", g_rank, g_size, mesh.indices.size(), chunk);
    } else {
      const size_t b = n * g_rank / g_size, e = n * (g_rank + 1) / g_size;
      mesh.indices = std::vector<decltype(mesh.indices)::value_type>(mesh.indices.begin() + b, mesh.indices.begin() + e);
      fprintf(stderr, "rank %d/%d: triangles [%zu, %zu)\n", g_rank, g_size, b, e);
    }
  }
  printf("scene '%s': %zu triangles, %zu spheres, %d x 3 sticks\n", sceneName.c_str(),
         mesh.indices.size(), spherePos.size(), wantTubes ? numSticks : 0);

  anari::Library lib = anari::loadLibrary(libName, statusFunc);
  if (!lib) { fprintf(stderr, "could not load %s\n", libName); return 1; }
  anari::Device d = anari::newDevice(lib, g_size > 1 ? "mpi" : "default");

  auto geom = anari::newObject<anari::Geometry>(d, "triangle");
  anari::setParameterArray1D(d, geom, "vertex.position",
                             (const float3 *)mesh.vertices.data(),
                             mesh.vertices.size());
  anari::setParameterArray1D(d, geom, "primitive.index",
                             (const uint3 *)mesh.indices.data(),
                             mesh.indices.size());
  anari::commitParameters(d, geom);

  auto mat = anari::newObject<anari::Material>(d, "matte");
  anari::setParameter(d, mat, "color", float3{0.7f, 0.7f, 0.7f});
  if (alphaMesh) {
    // stochastic transparency: forces barney's legacy (in-loop any-hit) path
    anari::setParameter(d, mat, "opacity", 0.5f);
    anari::setParameter(d, mat, "alphaMode", "blend");
  }
  anari::commitParameters(d, mat);

  std::vector<anari::Surface> surfaces;
  auto surf = anari::newObject<anari::Surface>(d);
  anari::setParameter(d, surf, "geometry", geom);
  anari::setParameter(d, surf, "material", mat);
  anari::commitParameters(d, surf);
  surfaces.push_back(surf);

  anari::Geometry sgeom = nullptr;
  anari::Material smat = nullptr;
  if (wantSpheres) {
    sgeom = anari::newObject<anari::Geometry>(d, "sphere");
    anari::setParameterArray1D(d, sgeom, "vertex.position", spherePos.data(), spherePos.size());
    anari::setParameter(d, sgeom, "radius", 0.02f);
    anari::commitParameters(d, sgeom);
    smat = anari::newObject<anari::Material>(d, "matte");
    anari::setParameter(d, smat, "color", float3{0.9f, 0.55f, 0.2f});
    anari::commitParameters(d, smat);
    auto ssurf = anari::newObject<anari::Surface>(d);
    anari::setParameter(d, ssurf, "geometry", sgeom);
    anari::setParameter(d, ssurf, "material", smat);
    anari::commitParameters(d, ssurf);
    surfaces.push_back(ssurf);
  }
  std::vector<anari::Object> extraObjs;
  if (wantTubes) {
    const char *types[3] = {"cylinder", "cone", "curve"};
    const float3 colors[3] = {{0.2f, 0.6f, 0.9f}, {0.9f, 0.3f, 0.4f}, {0.4f, 0.85f, 0.3f}};
    // TCRT_STICKS: subset of "cylinder,cone,curve" (default: all three)
    const std::string stickSel = getenv("TCRT_STICKS") ? getenv("TCRT_STICKS") : "cylinder,cone,curve";
    for (int k = 0; k < 3; k++) {
      if (stickSel.find(types[k]) == std::string::npos) continue;
      auto g = anari::newObject<anari::Geometry>(d, types[k]);
      anari::setParameterArray1D(d, g, "vertex.position", stickPos[k].data(), stickPos[k].size());
      if (k == 1) { // cone: per-vertex radii, tapering
        std::vector<float> r(stickPos[k].size());
        for (size_t i = 0; i < r.size(); i++) r[i] = (i & 1) ? 0.004f : 0.012f;
        anari::setParameterArray1D(d, g, "vertex.radius", r.data(), r.size());
      } else {
        anari::setParameter(d, g, "radius", 0.008f);
      }
      if (k == 2) { // curve: one segment per vertex pair
        std::vector<uint32_t> idx(numSticks);
        for (int i = 0; i < numSticks; i++) idx[i] = 2 * i;
        anari::setParameterArray1D(d, g, "primitive.index", idx.data(), idx.size());
      }
      anari::commitParameters(d, g);
      auto m = anari::newObject<anari::Material>(d, "matte");
      anari::setParameter(d, m, "color", colors[k]);
      anari::commitParameters(d, m);
      auto sf = anari::newObject<anari::Surface>(d);
      anari::setParameter(d, sf, "geometry", g);
      anari::setParameter(d, sf, "material", m);
      anari::commitParameters(d, sf);
      surfaces.push_back(sf);
      extraObjs.push_back(g);
      extraObjs.push_back(m);
    }
  }

  auto light = anari::newObject<anari::Light>(d, "directional");
  anari::setParameter(d, light, "direction", float3{0.4f, -1.f, 0.3f});
  anari::setParameter(d, light, "irradiance", 2.f);
  anari::commitParameters(d, light);

  auto world = anari::newObject<anari::World>(d);
  anari::Group group = nullptr;
  std::vector<anari::Instance> instances;
  if (wantInstances) {
    group = anari::newObject<anari::Group>(d);
    anari::setParameterArray1D(d, group, "surface", surfaces.data(), surfaces.size());
    anari::commitParameters(d, group);
    for (int j = 0; j < 3; j++)
      for (int i = 0; i < 3; i++) {
        const float a = 0.35f * (i + 3 * j), sc = 0.8f + 0.1f * ((i + j) % 3);
        const float c = cosf(a) * sc, sn = sinf(a) * sc;
        // column-major 4x4: rotation about y, uniform scale, translation
        const float xfm[16] = {c, 0, -sn, 0,  0, sc, 0, 0,  sn, 0, c, 0,
                               (i - 1) * 7.f, 0, (j - 1) * 7.f, 1};
        auto inst = anari::newObject<anari::Instance>(d, "transform");
        anariSetParameter(d, inst, "transform", ANARI_FLOAT32_MAT4, xfm);
        anari::setParameter(d, inst, "group", group);
        anari::commitParameters(d, inst);
        instances.push_back(inst);
      }
    anari::setParameterArray1D(d, world, "instance", instances.data(), instances.size());
    auto gg = anari::newObject<anari::Geometry>(d, "triangle");
    anari::setParameterArray1D(d, gg, "vertex.position", (const float3 *)ground.vertices.data(), ground.vertices.size());
    anari::setParameterArray1D(d, gg, "primitive.index", (const uint3 *)ground.indices.data(), ground.indices.size());
    anari::commitParameters(d, gg);
    auto gs = anari::newObject<anari::Surface>(d);
    anari::setParameter(d, gs, "geometry", gg);
    anari::setParameter(d, gs, "material", mat);
    anari::commitParameters(d, gs);
    anari::setParameterArray1D(d, world, "surface", &gs, 1);
    extraObjs.push_back(gg);
    extraObjs.push_back(gs);
  } else {
    anari::setParameterArray1D(d, world, "surface", surfaces.data(), surfaces.size());
  }
  // procedural cloud: structured-regular field + 1D transfer function
  anari::SpatialField field = nullptr;
  anari::Volume volume = nullptr;
  if (wantVolume) {
    const int NX = 192, NY = 64, NZ = 192;
    const float ext = 2.5f * std::max(gx, gy) + 1.f;
    std::vector<float> rho((size_t)NX * NY * NZ);
    for (int z = 0; z < NZ; z++)
      for (int y = 0; y < NY; y++)
        for (int x = 0; x < NX; x++) {
          const float px = (x + .5f) / NX, py = (y + .5f) / NY, pz = (z + .5f) / NZ;
          float v = 0.55f + 0.25f * sinf(9.f * px + 2.f * sinf(7.f * pz)) * sinf(11.f * pz + 3.f * py)
                  + 0.15f * sinf(23.f * px) * sinf(19.f * pz) * cosf(13.f * py);
          v *= std::max(0.f, 1.f - 1.3f * py); // thins out with height
          rho[((size_t)z * NY + y) * NX + x] = std::min(1.f, std::max(0.f, v));
        }
    field = anari::newObject<anari::SpatialField>(d, "structuredRegular");
    anari::setParameterArray3D(d, field, "data", rho.data(), NX, NY, NZ);
    anari::setParameter(d, field, "origin", float3{-0.5f * ext, 0.f, -0.5f * ext});
    anari::setParameter(d, field, "spacing", float3{ext / NX, 3.f / NY, ext / NZ});
    anari::commitParameters(d, field);
    volume = anari::newObject<anari::Volume>(d, "transferFunction1D");
    anari::setParameter(d, volume, "value", field);
    std::vector<float3> tfColor = {{0.2f, 0.3f, 0.8f}, {0.8f, 0.8f, 0.9f}, {1.f, 0.7f, 0.3f}};
    std::vector<float> tfOpacity = {0.f, 0.f, 0.15f, 0.6f, 1.f};
    anari::setParameterArray1D(d, volume, "color", tfColor.data(), tfColor.size());
    anari::setParameterArray1D(d, volume, "opacity", tfOpacity.data(), tfOpacity.size());
    anari::setParameter(d, volume, "valueRange", std::array<float, 2>{0.f, 1.f});
    anari::setParameter(d, volume, "unitDistance", 0.3f);
    anari::commitParameters(d, volume);
    anari::setParameterArray1D(d, world, "volume", &volume, 1);
  }
  tcrt_scene::AmrField amr;
  if (nasaVol) {
    const char *ap = getenv("TCRT_NASA_AMR");
    if (!ap || !tcrt_scene::loadAmr(ap, amr)) { fprintf(stderr, "nasavol: set TCRT_NASA_AMR\n"); return 1; }
    printf("AMR: %zu blocks, %zu cells\n", amr.blockLevel.size(), amr.data.size());
    field = anari::newObject<anari::SpatialField>(d, "blockStructured");
    anari::setParameterArray1D(d, field, "block.origin", amr.blockOrigin.data(), amr.blockOrigin.size());
    anari::setParameterArray1D(d, field, "block.dimensions", amr.blockDims.data(), amr.blockDims.size());
    anari::setParameterArray1D(d, field, "block.level", amr.blockLevel.data(), amr.blockLevel.size());
    anari::setParameterArray1D(d, field, "data", amr.data.data(), amr.data.size());
    anari::setParameter(d, field, "origin", float3{(float)amr.origin[0], (float)amr.origin[1], (float)amr.origin[2]});
    const float dx0 = (float)amr.dx0;
    anari::setParameter(d, field, "spacing", float3{dx0, dx0, dx0});
    anari::commitParameters(d, field);
    volume = anari::newObject<anari::Volume>(d, "transferFunction1D");
    anari::setParameter(d, volume, "value", field);
    // Mach 0.4..1.6: subsonic wake opaque-ish and blue, free stream (1.44) transparent
    std::vector<float3> tfColor = {{0.15f, 0.3f, 0.9f}, {0.4f, 0.75f, 1.f}, {1.f, 1.f, 1.f}, {1.f, 0.6f, 0.2f}};
    std::vector<float> tfOpacity = {0.8f, 0.6f, 0.35f, 0.15f, 0.05f, 0.f, 0.f, 0.f};
    anari::setParameterArray1D(d, volume, "color", tfColor.data(), tfColor.size());
    anari::setParameterArray1D(d, volume, "opacity", tfOpacity.data(), tfOpacity.size());
    anari::setParameter(d, volume, "valueRange", std::array<float, 2>{0.4f, 1.6f});
    anari::setParameter(d, volume, "unitDistance", 0.05f);
    anari::commitParameters(d, volume);
    anari::setParameterArray1D(d, world, "volume", &volume, 1);
  }
  anari::setParameterArray1D(d, world, "light", &light, 1);
  anari::commitParameters(d, world);

  auto camera = anari::newObject<anari::Camera>(d, "perspective");
  float3 dir = {cam.at.x - cam.pos.x, cam.at.y - cam.pos.y, cam.at.z - cam.pos.z};
  anari::setParameter(d, camera, "position", float3{cam.pos.x, cam.pos.y, cam.pos.z});
  anari::setParameter(d, camera, "direction", dir);
  anari::setParameter(d, camera, "up", float3{cam.up.x, cam.up.y, cam.up.z});
  anari::setParameter(d, camera, "aspect", float(W) / float(H));
  anari::setParameter(d, camera, "fovy", cam.fovy_deg * 3.14159265f / 180.f);
  anari::commitParameters(d, camera);

  auto renderer = anari::newObject<anari::Renderer>(d, "default");
  anari::setParameter(d, renderer, "pixelSamples", spp);
  anari::setParameter(d, renderer, "ambientRadiance", 0.3f);
  if (withCut) // keep the half-space x > -1 (cuts through several blobs)
    anari::setParameter(d, renderer, "cutPlane", std::array<float, 4>{1.f, 0.f, 0.f, 1.f});
  anari::commitParameters(d, renderer);

  auto frame = anari::newObject<anari::Frame>(d);
  anari::setParameter(d, frame, "size", uint2{(uint32_t)W, (uint32_t)H});
  anari::setParameter(d, frame, "channel.color", ANARI_UFIXED8_RGBA_SRGB);
  const bool wantIDs = getenv("TCRT_IDS") != nullptr;
  if (wantIDs) { // primary-hit depth + primitive ID, dumped raw next to the image
    anari::setParameter(d, frame, "channel.depth", ANARI_FLOAT32);
    anari::setParameter(d, frame, "channel.primitiveId", ANARI_UINT32);
  }
  anari::setParameter(d, frame, "renderer", renderer);
  anari::setParameter(d, frame, "camera", camera);
  anari::setParameter(d, frame, "world", world);
  anari::commitParameters(d, frame);

  // warmup (includes BVH build)
  auto t0 = std::chrono::steady_clock::now();
  anari::render(d, frame);
  anari::wait(d, frame);
  auto t1 = std::chrono::steady_clock::now();
  printf("first frame (incl. accel build): %.2f ms\n",
         std::chrono::duration<double, std::milli>(t1 - t0).count());
  for (int i = 0; i < 3; i++) { anari::render(d, frame); anari::wait(d, frame); }

  t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < frames; i++) {
    anari::render(d, frame);
    anari::wait(d, frame);
  }
  t1 = std::chrono::steady_clock::now();
  double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / frames;
  printf("RESULT ranks=%d lib=%s scene=%s %dx%d spp=%d tris=%zu spheres=%zu sticks=%d : %.3f ms/frame (%.1f fps)\n",
         g_size, libName, fullSceneName.c_str(), W, H, spp, totalTris, spherePos.size(),
         wantTubes ? 3 * numSticks : 0, ms, 1000.0 / ms);

  if (outFile && g_rank == 0) {
    auto fb = anari::map<uint32_t>(d, frame, "channel.color");
    FILE *f = fopen(outFile, "wb");
    fprintf(f, "P6\n%d %d\n255\n", (int)fb.width, (int)fb.height);
    for (int y = fb.height - 1; y >= 0; y--)
      for (uint32_t x = 0; x < fb.width; x++) {
        uint32_t p = fb.data[y * fb.width + x];
        unsigned char rgb[3] = {(unsigned char)(p & 0xff),
                                (unsigned char)((p >> 8) & 0xff),
                                (unsigned char)((p >> 16) & 0xff)};
        fwrite(rgb, 1, 3, f);
      }
    fclose(f);
    anari::unmap(d, frame, "channel.color");
    if (wantIDs) {
      auto dep = anari::map<float>(d, frame, "channel.depth");
      FILE *fd = fopen((std::string(outFile) + ".depth").c_str(), "wb");
      fwrite(dep.data, sizeof(float), dep.width * dep.height, fd);
      fclose(fd);
      anari::unmap(d, frame, "channel.depth");
      auto pid = anari::map<uint32_t>(d, frame, "channel.primitiveId");
      FILE *fp = fopen((std::string(outFile) + ".prim").c_str(), "wb");
      fwrite(pid.data, sizeof(uint32_t), pid.width * pid.height, fp);
      fclose(fp);
      anari::unmap(d, frame, "channel.primitiveId");
    }
  }

  anari::release(d, frame);
  anari::release(d, renderer);
  anari::release(d, camera);
  anari::release(d, world);
  anari::release(d, light);
  for (auto s : surfaces) anari::release(d, s);
  if (sgeom) anari::release(d, sgeom);
  if (smat) anari::release(d, smat);
  for (auto o : extraObjs) anari::release(d, o);
  if (volume) anari::release(d, volume);
  for (auto i : instances) anari::release(d, i);
  if (group) anari::release(d, group);
  if (field) anari::release(d, field);
  anari::release(d, mat);
  anari::release(d, geom);
  anari::release(d, d);
  anari::unloadLibrary(lib);
#ifdef TCRT_MPI
  MPI_Finalize();
#endif
  return 0;
}
