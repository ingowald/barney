// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "rtcore/sycl/Device.h"
#include "rtcore/sycl/Texture.h"
#include "rtcore/sycl/Buffer.h"
#include "rtcore/sycl/Geom.h"
#include "rtcore/sycl/Group.h"
#include "rtcore/sycl/Denoiser.h"

namespace BARNEY_NS {
  namespace rtc {

    /*! all sycl devices that embree can do (hardware) ray tracing
        on; embree only supports level-zero GPU devices */
    static const std::vector<sycl::device> &getEmbreeCapableDevices()
    {
      static std::vector<sycl::device> devices = [](){
        std::vector<sycl::device> result;
        for (auto &dev : sycl::device::get_devices(sycl::info::device_type::gpu)) {
          if (dev.get_backend() != sycl::backend::ext_oneapi_level_zero)
            continue;
          if (!rtcIsSYCLDeviceSupported(dev))
            continue;
          result.push_back(dev);
        }
        return result;
      }();
      return devices;
    }

    int physicalDeviceCount()
    { return (int)getEmbreeCapableDevices().size(); }

    size_t getPhysicalDeviceHash(int gpuID)
    { return (size_t)gpuID; }

    static void embreeErrorFunction(void *, RTCError error, const char *str)
    {
      std::cerr << "#barney(sycl): embree error " << (int)error
                << ": " << (str ? str : "") << std::endl;
    }

    static sycl::queue createQueue(int physicalGPU)
    {
      auto &devices = getEmbreeCapableDevices();
      if (physicalGPU < 0 || physicalGPU >= (int)devices.size())
        throw std::runtime_error
          ("#barney(sycl): no embree-capable (level zero) GPU with ID "
           +std::to_string(physicalGPU));
      return sycl::queue(devices[physicalGPU],
                         sycl::property_list{sycl::property::queue::in_order()});
    }

    Device::Device(int physicalGPU)
      : queue(createQueue(physicalGPU)),
        physicalID(physicalGPU)
    {
      embreeDevice = rtcNewSYCLDevice(queue.get_context(),"verbose=0");
      if (!embreeDevice) {
        RTCError err = rtcGetDeviceError(nullptr);
        throw std::runtime_error
          (std::string("#barney(sycl): could not create embree sycl device: ")
           +rtcGetErrorString(err));
      }
      rtcSetDeviceErrorFunction(embreeDevice,embreeErrorFunction,nullptr);
      rtcSetDeviceSYCLDevice(embreeDevice,queue.get_device());
    }

    Device::~Device()
    {
      destroy();
    }

    std::string Device::toString() const
    {
      return "rtc::sycl::Device("
        +queue.get_device().get_info<sycl::info::device::name>()+")";
    }

    void Device::destroy()
    {
      if (embreeDevice) {
        sync();
        rtcReleaseDevice(embreeDevice);
        embreeDevice = 0;
      }
    }

    void *Device::allocMem(size_t numBytes)
    {
      if (!numBytes) return nullptr;
      /* note on the padding: embree requires that the last element of
         a shared vertex/index buffer can be read with a 16-byte load
         (and checks that it can, in rtcSetSharedGeometryBuffer). With
         shared USM memory, reading past the end of an allocation
         whose pages currently live on the GPU segfaults on the host,
         because the driver only migrates pages that belong to an
         allocation. So always pad allocations by 16 bytes. */
      const size_t padding = 16;
      // 32-byte alignment, because NanoVDB grids require that
      void *mem = sycl::aligned_alloc_shared(32,numBytes+padding,queue);
      if (!mem) throw std::bad_alloc();
      return mem;
    }

    Denoiser *Device::createDenoiser()
    {
      // no denoiser on this backend (yet)
      return nullptr;
    }

    // ------------------------------------------------------------------
    // group/accel stuff
    // ------------------------------------------------------------------

    Group *
    Device::createTrianglesGroup(const std::vector<Geom *> &geoms)
    { return new TrianglesGroup(this,geoms); }

    Group *
    Device::createUserGeomsGroup(const std::vector<Geom *> &geoms)
    { return new UserGeomGroup(this,geoms); }

    Group *
    Device::createInstanceGroup(const std::vector<Group *>  &groups,
                                const std::vector<int>      &instIDs,
                                const std::vector<affine3f> &xfms)
    { return new InstanceGroup(this,groups,instIDs,xfms); }

    void Device::freeGroup(Group *group)
    { sync(); delete group; }

    // ------------------------------------------------------------------
    // geom stuff
    // ------------------------------------------------------------------

    void Device::freeGeom(Geom *geom)
    { sync(); delete geom; }

    void Device::freeGeomType(GeomType *gt)
    { delete gt; }

    // ------------------------------------------------------------------
    // textures and buffers
    // ------------------------------------------------------------------

    TextureData *Device::createTextureData(vec3i dims,
                                           rtc::DataType format,
                                           const void *texels)
    { return new TextureData(this,dims,format,texels); }

    void Device::freeTextureData(TextureData *td)
    { sync(); delete td; }

    void Device::freeTexture(Texture *tex)
    { sync(); delete tex; }

    Buffer *Device::createBuffer(size_t numBytes,
                                 const void *initValues)
    { return new Buffer(this,numBytes,initValues); }

    void Device::freeBuffer(Buffer *buffer)
    { sync(); delete buffer; }

    void Device::buildPipeline()
    {}

    void Device::buildSBT()
    {}

  }
}
