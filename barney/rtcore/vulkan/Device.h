// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "rtcore/vulkan/vulkan-common.h"

namespace BARNEY_NS {
  namespace rtc {

    struct Device;
    struct Denoiser;
    struct Group;
    struct Buffer;
    struct Geom;
    struct GeomType;
    struct Texture;
    struct TextureData;
    struct VulkanContext;

    int physicalDeviceCount();

    /*! get a unique hash for a given physical device. */
    size_t getPhysicalDeviceHash(int gpuID);

    /*! enable peer access between these gpus, and return true if
        successful. We only ever have a single physical device, whose
        memory is shared by all rtc::Device's created on it */
    inline bool enablePeerAccess(const std::vector<int> &gpuIDs)
    { return true; }

    rtc::AccelHandle getAccelHandle(Group *ig);

    struct TraceKernel2D {
      TraceKernel2D(Device *device, size_t sizeOfLP);
      void launch(vec2i launchDims,
                  const void *kernelData);
      Device *const device;
      size_t  const sizeOfLP;
    };

    struct Device {
      Device(int physicalGPU);
      virtual ~Device();

      std::string toString() const;

      /*! returns a string that describes what kind of compute device
          this is (eg, "cuda" vs "cpu" */
      std::string computeType() const { return "vulkan"; }

      /*! returns a string that describes what kind of trace device
          this is (eg, "optix" vs "embree" */
      std::string traceType() const { return "vulkan"; }

      // ==================================================================
      // denoiser
      // ==================================================================
      /*! we have no way of denoising (yet) */
      Denoiser *createDenoiser() { return nullptr; }

      // ==================================================================
      // basic compute stuff
      // ==================================================================
      /*! note all of vulkanite's operations are synchronous, so there
          is no difference between copy() and copyAsync() */
      void copyAsync(void *dst, const void *src, size_t numBytes);
      void copy(void *dst, const void *src, size_t numBytes)
      { copyAsync(dst,src,numBytes); }
      void *allocHost(size_t numBytes);
      void freeHost(void *mem);
      void memsetAsync(void *mem, int value, size_t size);
      void *allocMem(size_t numBytes);
      void freeMem(void *mem);
      void sync() {/*no-op; everything is synchronous*/}

      /*! sets this gpu as active, and returns physical ID of GPU that
        was active before */
      int setActive() const { return 0; }

      /*! restores the gpu whose ID was previously returend by setActive() */
      void restoreActive(int oldActive) const {}

      // ==================================================================
      // buffer stuff
      // ==================================================================
      Buffer *createBuffer(size_t numBytes,
                           const void *initValues = 0);
      void freeBuffer(Buffer *);

      // ==================================================================
      // texture stuff
      // ==================================================================
      TextureData *createTextureData(vec3i dims,
                                     rtc::DataType format,
                                     const void *texels);
      void freeTextureData(TextureData *);
      void freeTexture(Texture *);

      // ==================================================================
      // ray tracing pipeline related stuff
      // ==================================================================
      void buildPipeline();
      void buildSBT();

      void freeGeomType(GeomType *);
      void freeGeom(Geom *);

      Group *
      createTrianglesGroup(const std::vector<Geom *> &geoms);

      Group *
      createUserGeomsGroup(const std::vector<Geom *> &geoms);

      Group *
      createInstanceGroup(const std::vector<Group *>  &groups,
                          const std::vector<int>      &instIDs,
                          const std::vector<affine3f> &xfms);

      void freeGroup(Group *);

      VulkanContext *const context;
      int            const physicalID;
    };

  }
}

/*! slang programs are found by name, so unlike other backends we don't
    need to know which module they are in */
#define RTC_IMPORT_USER_GEOM(moduleName,typeName,DDType,has_ah,has_ch)  \
  ::BARNEY_NS::rtc::GeomType *                                          \
  createGeomType_##typeName(::BARNEY_NS::rtc::Device *device)           \
  {                                                                     \
    return new ::BARNEY_NS::rtc::GeomType                               \
      (device,::BARNEY_NS::rtc::GeomType::USER,                         \
       #typeName,sizeof(DDType),has_ah,has_ch);                         \
  }

#define RTC_IMPORT_TRIANGLES_GEOM(moduleName,typeName,DDType,has_ah,has_ch) \
  ::BARNEY_NS::rtc::GeomType *                                          \
  createGeomType_##typeName(::BARNEY_NS::rtc::Device *device)           \
  {                                                                     \
    return new ::BARNEY_NS::rtc::GeomType                               \
      (device,::BARNEY_NS::rtc::GeomType::TRIANGLES,                    \
       #typeName,sizeof(DDType),has_ah,has_ch);                         \
  }

/*! there's only a single ray gen program in all of barney (traceRays),
    which the vulkan context creates upon startup */
#define RTC_IMPORT_TRACE2D(fileNameBase,kernelName,sizeOfLP)            \
  ::BARNEY_NS::rtc::TraceKernel2D *                                     \
  createTrace_##kernelName(::BARNEY_NS::rtc::Device *device)            \
  {                                                                     \
    return new ::BARNEY_NS::rtc::TraceKernel2D(device,sizeOfLP);        \
  }
