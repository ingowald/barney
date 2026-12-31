#include <anari/anari.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>

int main() {
  ANARILibrary library = anariLoadLibrary("barney", nullptr, nullptr);
  if (!library) {
    std::cerr << "Could not load Barney's ANARI library.\n";
    return 1;
  }
  ANARIDevice device = anariNewDevice(library, "default");
  if (!device) {
    anariUnloadLibrary(library);
    return 1;
  }
  anariCommitParameters(device, device);
  auto set = [&](ANARIObject object, const char *name, ANARIDataType type, const auto &value) {
    anariSetParameter(device, object, name, type, &value);
  };
  auto commit = [&](ANARIObject object) { anariCommitParameters(device, object); };
  auto array = [&](const void *values, ANARIDataType type, uint64_t count) {
    return anariNewArray1D(device, values, nullptr, nullptr, type, count);
  };

  // A scalar grid with x as the fastest-varying index.
  constexpr unsigned n = 48;
  constexpr float step = 2.f / (n - 1);
  std::vector<float> voxels(n * n * n);
  for (unsigned z = 0; z < n; ++z)
    for (unsigned y = 0; y < n; ++y)
      for (unsigned x = 0; x < n; ++x) {
        const float px = x * step - 1.f, py = y * step - 1.f, pz = z * step - 1.f;
        const float r = std::sqrt(px * px + py * py + pz * pz);
        const float shell = std::exp(-150.f * (r - 0.62f) * (r - 0.62f));
        const float core = std::exp(-11.f * (px * px + py * py + pz * pz));
        voxels[x + n * (y + n * z)] = std::min(1.f, 0.72f * shell + core);
      }

  const float origin[3] = {-1.f, -1.f, -1.f};
  const float spacing[3] = {step, step, step};
  auto data = anariNewArray3D(device, voxels.data(), nullptr, nullptr, ANARI_FLOAT32, n, n, n);
  auto field = anariNewSpatialField(device, "structuredRegular");
  set(field, "data", ANARI_ARRAY3D, data);
  set(field, "origin", ANARI_FLOAT32_VEC3, origin);
  set(field, "spacing", ANARI_FLOAT32_VEC3, spacing);
  commit(field);

  const float color[4][3] = {{0.03f, 0.05f, 0.1f}, {0.02f, 0.32f, 0.65f},
                            {0.15f, 0.7f, 0.55f}, {1.f, 0.53f, 0.12f}};
  const float opacity[4] = {0.f, 0.f, 0.22f, 0.65f};
  const float range[2] = {0.f, 1.f};
  auto colors = array(color, ANARI_FLOAT32_VEC3, 4);
  auto opacities = array(opacity, ANARI_FLOAT32, 4);
  auto volume = anariNewVolume(device, "transferFunction1D");
  set(volume, "value", ANARI_SPATIAL_FIELD, field);
  set(volume, "valueRange", ANARI_FLOAT32_BOX1, range);
  set(volume, "color", ANARI_ARRAY1D, colors);
  set(volume, "opacity", ANARI_ARRAY1D, opacities);
  set(volume, "unitDistance", ANARI_FLOAT32, 0.24f);
  commit(volume);

  auto volumes = array(&volume, ANARI_VOLUME, 1);
  auto world = anariNewWorld(device);
  set(world, "volume", ANARI_ARRAY1D, volumes);
  commit(world);
  const float eye[3] = {0.f, 0.f, 3.f}, direction[3] = {0.f, 0.f, -1.f};
  auto camera = anariNewCamera(device, "perspective");
  set(camera, "position", ANARI_FLOAT32_VEC3, eye);
  set(camera, "direction", ANARI_FLOAT32_VEC3, direction);
  set(camera, "fovy", ANARI_FLOAT32, 0.67f); // Radians.
  commit(camera);
  auto renderer = anariNewRenderer(device, "default");
  const float background[4] = {0.025f, 0.03f, 0.04f, 1.f};
  set(renderer, "background", ANARI_FLOAT32_VEC4, background);
  set(renderer, "pixelSamples", ANARI_INT32, 128);
  commit(renderer);
  auto frame = anariNewFrame(device);
  const uint32_t size[2] = {384, 384};
  set(frame, "size", ANARI_UINT32_VEC2, size);
  set(frame, "channel.color", ANARI_DATA_TYPE, ANARI_UFIXED8_RGBA_SRGB);
  set(frame, "world", ANARI_WORLD, world);
  set(frame, "camera", ANARI_CAMERA, camera);
  set(frame, "renderer", ANARI_RENDERER, renderer);
  commit(frame);

  anariRenderFrame(device, frame);
  anariFrameReady(device, frame, ANARI_WAIT);
  uint32_t width = 0, height = 0;
  ANARIDataType format = ANARI_UNKNOWN;
  const auto *rgba = static_cast<const char *>(
      anariMapFrame(device, frame, "channel.color", &width, &height, &format));
  bool saved = false;
  if (rgba && format == ANARI_UFIXED8_RGBA_SRGB) {
    std::ofstream image("structured-volume.ppm", std::ios::binary);
    image << "P6\n" << width << ' ' << height << "\n255\n";
    for (uint32_t row = height; row > 0; --row)
      for (uint32_t x = 0; x < width; ++x)
        image.write(rgba + 4 * (static_cast<size_t>(row - 1) * width + x), 3);
    image.close();
    saved = static_cast<bool>(image);
  }
  if (rgba) anariUnmapFrame(device, frame, "channel.color");
  for (ANARIObject object :
       {ANARIObject(frame), ANARIObject(renderer), ANARIObject(camera), ANARIObject(world),
        ANARIObject(volumes), ANARIObject(volume), ANARIObject(opacities), ANARIObject(colors),
        ANARIObject(field), ANARIObject(data), ANARIObject(device)})
    anariRelease(device, object);
  anariUnloadLibrary(library);
  if (!saved) std::cerr << "Could not write structured-volume.ppm.\n";
  return saved ? 0 : 1;
}
