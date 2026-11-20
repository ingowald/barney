// Procedural benchmark scene shared by the barney harness and the TCRT prototype,
// so both trace bit-identical geometry.
#pragma once
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <vector>

namespace tcrt_scene {

struct float3_ { float x, y, z; };
struct int3_ { int x, y, z; };

struct Mesh {
  std::vector<float3_> vertices;
  std::vector<int3_> indices;
};

struct CameraDesc {
  float3_ pos, at, up;
  float fovy_deg;
};

// "blobs": a gridX x gridY field of displaced lat-long spheres sitting on a
// ground plane. Each blob has 2*tessU*tessV triangles. Displacement makes the
// surfaces bumpy so rays hit many small, irregularly oriented triangles, and
// the oblique camera gives real depth complexity (occluded blobs behind blobs).
inline Mesh makeBlobs(int gridX = 4, int gridY = 4, int tessU = 512,
                      int tessV = 256)
{
  Mesh m;
  const float PI = 3.14159265358979f;
  for (int gy = 0; gy < gridY; gy++)
    for (int gx = 0; gx < gridX; gx++) {
      const int base = (int)m.vertices.size();
      const float cx = (gx - 0.5f * (gridX - 1)) * 2.5f;
      const float cz = (gy - 0.5f * (gridY - 1)) * 2.5f;
      const float seed = 1.3f * gx + 2.7f * gy;
      for (int v = 0; v <= tessV; v++) {
        const float theta = PI * v / tessV;
        for (int u = 0; u <= tessU; u++) {
          const float phi = 2.f * PI * (u % tessU) / tessU;
          float nx = sinf(theta) * cosf(phi);
          float ny = cosf(theta);
          float nz = sinf(theta) * sinf(phi);
          float r = 1.f
              + 0.15f * sinf(7.f * nx + seed) * sinf(5.f * ny + 2.f * seed)
              + 0.05f * sinf(23.f * nz + 3.f * seed) * cosf(19.f * nx)
              + 0.02f * sinf(61.f * ny + seed) * sinf(53.f * nz);
          m.vertices.push_back({cx + r * nx, 1.1f + r * ny, cz + r * nz});
        }
      }
      const int rowLen = tessU + 1;
      for (int v = 0; v < tessV; v++)
        for (int u = 0; u < tessU; u++) {
          int a = base + v * rowLen + u;
          int b = a + 1;
          int c = a + rowLen;
          int d = c + 1;
          if (v != 0) m.indices.push_back({a, c, b});
          if (v != tessV - 1) m.indices.push_back({b, c, d});
        }
    }
  // ground plane, 2 triangles
  const int base = (int)m.vertices.size();
  const float G = 2.5f * (gridX + gridY);
  m.vertices.push_back({-G, 0.f, -G});
  m.vertices.push_back({+G, 0.f, -G});
  m.vertices.push_back({+G, 0.f, +G});
  m.vertices.push_back({-G, 0.f, +G});
  m.indices.push_back({base + 0, base + 2, base + 1});
  m.indices.push_back({base + 0, base + 3, base + 2});
  return m;
}

// Particle cloud for sphere benchmarks: clustered (Gaussian blobs around
// the same grid centers as makeBlobs) plus a uniform haze, deterministic.
template <typename V3>
inline std::vector<V3> makeParticles(int n, int gridX = 4, int gridY = 4)
{
  std::vector<V3> p(n);
  uint32_t st = 0x9e3779b9u;
  auto rnd = [&]() { st ^= st << 13; st ^= st >> 17; st ^= st << 5; return (st & 0xffffff) / 16777216.f; };
  auto gauss = [&]() { float u = std::max(rnd(), 1e-7f), v = rnd(); return sqrtf(-2.f * logf(u)) * cosf(6.2831853f * v); };
  for (int i = 0; i < n; i++) {
    if (i % 4 == 3) { // haze
      p[i] = V3{(rnd() - 0.5f) * 2.5f * gridX, 0.05f + 2.5f * rnd(), (rnd() - 0.5f) * 2.5f * gridY};
    } else {
      const int c = (int)(rnd() * gridX * gridY) % (gridX * gridY);
      const float cx = (c % gridX - 0.5f * (gridX - 1)) * 2.5f;
      const float cz = (c / gridX - 0.5f * (gridY - 1)) * 2.5f;
      p[i] = V3{cx + 0.45f * gauss(), 1.1f + 0.45f * gauss(), cz + 0.45f * gauss()};
    }
  }
  return p;
}

inline CameraDesc defaultCamera(int gridX = 4, int gridY = 4)
{
  CameraDesc c;
  const float s = 1.25f * (gridX > gridY ? gridX : gridY);
  c.pos = {-1.1f * s, 0.9f * s, -1.6f * s};
  c.at = {0.f, 0.8f, 0.f};
  c.up = {0.f, 1.f, 0.f};
  c.fovy_deg = 40.f;
  return c;
}

} // namespace tcrt_scene
