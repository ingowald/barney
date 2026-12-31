#include <anari/anari.h>
#include <iostream>

int main() {
  auto status = [](const void *, ANARIDevice, ANARIObject, ANARIDataType,
                   ANARIStatusSeverity severity, ANARIStatusCode, const char *message) {
    if (severity <= ANARI_SEVERITY_WARNING) std::cerr << message << '\n';
  };
  const auto library = anariLoadLibrary("barney", status, nullptr);
  if (!library) return 1;
  auto print = [](const char **names) {
    for (; names && *names; ++names) std::cout << "  " << *names << '\n';
  };
  std::cout << "Device subtypes:\n";
  print(anariGetDeviceSubtypes(library));
  std::cout << "Extensions on default:\n";
  print(anariGetDeviceExtensions(library, "default"));
  const auto device = anariNewDevice(library, "default");
  if (!device) {
    anariUnloadLibrary(library);
    return 1;
  }
  anariCommitParameters(device, device);
  std::cout << "Spatial field subtypes:\n";
  print(anariGetObjectSubtypes(device, ANARI_SPATIAL_FIELD));
  std::cout << "Volume subtypes:\n";
  print(anariGetObjectSubtypes(device, ANARI_VOLUME));
  anariRelease(device, device);
  anariUnloadLibrary(library);
}
