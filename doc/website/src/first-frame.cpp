#include <anari/anari.h>
#include <cstdint>
#include <fstream>
#include <iostream>

int main() {
  ANARILibrary library = anariLoadLibrary("barney", nullptr, nullptr);
  if (!library) {
    std::cerr << "Could not load the Barney ANARI library.\n";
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

  // One triangle, facing the camera.
  const float positions[3][3] = {{-0.8f, -0.65f, 0.f}, {0.8f, -0.65f, 0.f}, {0.f, 0.8f, 0.f}};
  const float green[3] = {0.32f, 0.72f, 0.04f};
  auto vertices = array(positions, ANARI_FLOAT32_VEC3, 3);
  auto geometry = anariNewGeometry(device, "triangle");
  set(geometry, "vertex.position", ANARI_ARRAY1D, vertices);
  commit(geometry);
  auto material = anariNewMaterial(device, "matte");
  set(material, "color", ANARI_FLOAT32_VEC3, green);
  commit(material);
  auto surface = anariNewSurface(device);
  set(surface, "geometry", ANARI_GEOMETRY, geometry);
  set(surface, "material", ANARI_MATERIAL, material);
  commit(surface);

  const float direction[3] = {0.f, 0.f, -1.f};
  auto light = anariNewLight(device, "directional");
  set(light, "direction", ANARI_FLOAT32_VEC3, direction);
  set(light, "irradiance", ANARI_FLOAT32, 3.f);
  commit(light);
  auto surfaces = array(&surface, ANARI_SURFACE, 1);
  auto lights = array(&light, ANARI_LIGHT, 1);
  auto world = anariNewWorld(device);
  set(world, "surface", ANARI_ARRAY1D, surfaces);
  set(world, "light", ANARI_ARRAY1D, lights);
  commit(world);

  const float eye[3] = {0.f, 0.f, 3.f};
  auto camera = anariNewCamera(device, "perspective");
  set(camera, "position", ANARI_FLOAT32_VEC3, eye);
  set(camera, "direction", ANARI_FLOAT32_VEC3, direction);
  commit(camera);
  auto renderer = anariNewRenderer(device, "default");
  const float background[4] = {0.025f, 0.03f, 0.025f, 1.f};
  set(renderer, "background", ANARI_FLOAT32_VEC4, background);
  commit(renderer);
  auto frame = anariNewFrame(device);
  const uint32_t size[2] = {512, 512};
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
    std::ofstream image("first-frame.ppm", std::ios::binary);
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
        ANARIObject(lights), ANARIObject(surfaces), ANARIObject(light), ANARIObject(surface),
        ANARIObject(material), ANARIObject(geometry), ANARIObject(vertices), ANARIObject(device)})
    anariRelease(device, object);
  anariUnloadLibrary(library);
  if (!saved) std::cerr << "Could not write first-frame.ppm.\n";
  return saved ? 0 : 1;
}
