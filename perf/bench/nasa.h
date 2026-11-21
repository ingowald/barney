// NASA LAVA Cartesian case (Genesis capsule, Mach 1.44, wall-modelled LES):
// capsule surface (.vtp, raw appended binary) + isosurfaces extracted from the
// AMR volume by perf/data/nasa_iso.py (.tri: uint64 count, float32 [T][3][3]).
#pragma once
#include "scene.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <array>

namespace tcrt_scene {

  /*! triangles of a VTK XML PolyData file with raw appended data
      (Points Float32, Polys connectivity/offsets Int64, header UInt64) */
  inline bool loadVtpTriangles(const char *path, Mesh &m)
  {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return false; }
    std::vector<char> buf;
    fseek(f, 0, SEEK_END); buf.resize(ftell(f)); fseek(f, 0, SEEK_SET);
    if (fread(buf.data(), 1, buf.size(), f) != buf.size()) { fclose(f); return false; }
    fclose(f);
    const std::string s(buf.data(), buf.size());
    const size_t app = s.find("<AppendedData");
    const size_t data = s.find('_', app) + 1;
    auto offsetOf = [&](const char *tag) -> long {
      // offset="N" of the DataArray after 'tag' (in the XML header)
      size_t p = s.find(tag);
      if (p == std::string::npos || p > app) return -1;
      p = s.find("offset=\"", p);
      return p == std::string::npos ? -1 : atol(s.c_str() + p + 8);
    };
    auto block = [&](long ofs, uint64_t &bytes) -> const char * {
      memcpy(&bytes, buf.data() + data + ofs, 8);
      return buf.data() + data + ofs + 8;
    };
    const long oPts = offsetOf("<Points>"), oCon = offsetOf("Name=\"connectivity\""),
               oOfs = offsetOf("Name=\"offsets\"");
    if (oPts < 0 || oCon < 0 || oOfs < 0) { fprintf(stderr, "%s: unexpected layout\n", path); return false; }
    uint64_t nb;
    const float *pts = (const float *)block(oPts, nb);
    const size_t np = nb / 12, base = m.vertices.size();
    for (size_t i = 0; i < np; i++) m.vertices.push_back({pts[3*i], pts[3*i+1], pts[3*i+2]});
    const int64_t *con = (const int64_t *)block(oCon, nb);
    const int64_t *ofs = (const int64_t *)block(oOfs, nb);
    const size_t npoly = nb / 8;
    int64_t start = 0;
    for (size_t p = 0; p < npoly; p++) {          // fan-triangulate each polygon
      const int64_t end = ofs[p];
      for (int64_t k = start + 1; k + 1 < end; k++)
        m.indices.push_back({int(base + con[start]), int(base + con[k]), int(base + con[k+1])});
      start = end;
    }
    return true;
  }

  /*! triangle soup from nasa_iso.py; maxTris > 0 keeps an evenly spaced subset */
  inline bool loadTriSoup(const char *path, Mesh &m, size_t maxTris = 0)
  {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return false; }
    uint64_t n = 0;
    if (fread(&n, 8, 1, f) != 1) { fclose(f); return false; }
    const size_t keep = (maxTris && maxTris < n) ? maxTris : n;
    const size_t base = m.vertices.size();
    m.vertices.resize(base + 3 * keep);
    if (keep == n) {
      if (fread(&m.vertices[base], 36, n, f) != n) { fclose(f); return false; }
    } else {
      // evenly spaced triangles (the file is ordered by level and box)
      std::vector<float3_> tri(3);
      for (size_t i = 0; i < keep; i++) {
        const uint64_t src = (uint64_t)((double)i * n / keep);
        fseeko(f, 8 + (off_t)src * 36, SEEK_SET);
        if (fread(&m.vertices[base + 3*i], 36, 1, f) != 1) { fclose(f); return false; }
      }
    }
    fclose(f);
    m.indices.reserve(m.indices.size() + keep);
    for (size_t i = 0; i < keep; i++)
      m.indices.push_back({int(base + 3*i), int(base + 3*i + 1), int(base + 3*i + 2)});
    return true;
  }

  /*! side view of the capsule (x in [0, 0.94], radius 0.73) and its wake (+x) */
  inline CameraDesc nasaCamera()
  {
    CameraDesc c;
    c.pos = {-1.6f, -5.2f, 2.1f};
    c.at  = {1.7f, 0.f, 0.f};
    c.up  = {0.f, 0.f, 1.f};
    c.fovy_deg = 42.f;
    return c;
  }
}

namespace tcrt_scene {
  /*! AMR field from perf/data/nasa_amr.py (barney/ANARI 'blockStructured' layout) */
  struct AmrField {
    double origin[3] = {0, 0, 0}, dx0 = 1;
    std::vector<std::array<int, 3>> blockOrigin, blockDims;
    std::vector<int> blockLevel;
    std::vector<float> data;
  };
  inline bool loadAmr(const char *path, AmrField &a)
  {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return false; }
    char magic[8]; uint64_t n = 0;
    bool ok = fread(magic, 1, 8, f) == 8 && !memcmp(magic, "BNAMR001", 8)
      && fread(&n, 8, 1, f) == 1 && fread(a.origin, 8, 3, f) == 3 && fread(&a.dx0, 8, 1, f) == 1;
    a.blockOrigin.resize(n); a.blockDims.resize(n); a.blockLevel.resize(n);
    ok = ok && fread(a.blockOrigin.data(), 12, n, f) == n && fread(a.blockDims.data(), 12, n, f) == n
      && fread(a.blockLevel.data(), 4, n, f) == n;
    size_t cells = 0;
    for (auto &d : a.blockDims) cells += (size_t)d[0] * d[1] * d[2];
    a.data.resize(cells);
    ok = ok && fread(a.data.data(), 4, cells, f) == cells;
    fclose(f);
    if (!ok) fprintf(stderr, "%s: bad AMR file\n", path);
    return ok;
  }
}
