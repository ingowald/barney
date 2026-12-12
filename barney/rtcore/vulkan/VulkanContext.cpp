// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "rtcore/vulkan/VulkanContext.h"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace BARNEY_NS {
  namespace rtc {

    typedef std::lock_guard<std::recursive_mutex> Lock;

    /*! number of threads per vulkan work group; MUST match
        RTC_WORKGROUP_SIZE in rtcore/vulkan/slang/compute.slang.h */
    enum { WORKGROUP_SIZE = 64 };
    /*! vulkan only guarantees 65535 work groups per dimension */
    enum { MAX_GROUPS_X = 32768 };
    enum { MAX_GROUPS_Y = 65535 };
    
    /*! copies smaller than this are done on the host even if both
        source and target are on the device */
    enum { MIN_DEVICE_COPY = 64*1024 };

    /*! the host can read from device memory, but only at a rate that
        makes it worth using a staging buffer for anything larger than
        this */
    enum { MIN_STAGED_READ = 4*1024 };
    /*! larger reads get done in multiple chunks of this size */
    enum { MAX_STAGING_SIZE = 64*1024*1024 };

    /*! arguments of the rtcCopyWords kernel, see slang/util.slang */
    struct CopyWordsArgs {
      uint64_t dst;
      uint64_t src;
      uint32_t numWords;
    };

    static VKNDriverInstance getDriverInstance()
    {
      static VKNDriverInstance instance = []() {
        // discrete GPUs first; ask for integrated ones only if there
        // isn't any, because vulkanite opens every device that matches
        for (auto type : { VKN_DEVICE_TYPE_DISCRETE, VKN_DEVICE_TYPE_INTEGRATED }) {
          VKNDriverInstance di = vknInitialize(type);
          if (di && vknDeviceCount(di) > 0) return di;
        }
        return (VKNDriverInstance)0;
      }();
      return instance;
    }

    bool VulkanContext::available()
    {
      return getDriverInstance() != 0;
    }

    VulkanContext *VulkanContext::get()
    {
      // intentionally never freed: by the time static objects get
      // destroyed the vulkan driver may already have been unloaded
      static VulkanContext *singleton = new VulkanContext;
      return singleton;
    }

    /*! return names of all entry points in given SPIR-V module */
    static std::vector<std::string>
    findEntryPoints(const DeviceModule &module)
    {
      enum { SPIRV_HEADER_WORDS = 5, SPIRV_OP_ENTRY_POINT = 15 };
      std::vector<uint32_t> words(module.size/sizeof(uint32_t));
      memcpy(words.data(),module.begin,words.size()*sizeof(uint32_t));
      std::vector<std::string> result;
      size_t pos = SPIRV_HEADER_WORDS;
      while (pos < words.size()) {
        const uint32_t numWords = words[pos] >> 16;
        const uint32_t opCode   = words[pos] & 0xffff;
        if (numWords == 0 || pos+numWords > words.size())
          throw std::runtime_error
            (std::string("#barney.vulkan: invalid SPIR-V in module ")+module.name);
        // [0]=opcode, [1]=execution model, [2]=function ID, [3...]=name
        if (opCode == SPIRV_OP_ENTRY_POINT && numWords > 3) {
          const char *name = (const char *)&words[pos+3];
          const size_t maxLen = (numWords-3)*sizeof(uint32_t);
          result.push_back(std::string(name,strnlen(name,maxLen)));
        }
        pos += numWords;
      }
      return result;
    }

    VulkanContext::VulkanContext()
    {
      VKNDriverInstance instance = getDriverInstance();
      if (!instance)
        throw std::runtime_error
          ("#barney.vulkan: could not find any suitable vulkan device");
      VKNDevice device = vknDeviceGet(instance,0);
      deviceName = vknDeviceName(device);
      vkn = vknContextCreate(device,sizeof(TraceLaunchConstants));
      if (!vkn)
        throw std::runtime_error
          ("#barney.vulkan: could not create vulkanite context");

      for (const DeviceModule *module = deviceModules; module->name; module++)
        for (auto &entryPoint : findEntryPoints(*module))
          entryPoints[entryPoint] = { module };

      // vulkanite can not launch any kernels - not even compute kernels
      // - until it has built a ray tracing pipeline, so create the
      // programs that don't depend on any geometry right away.
      const uint64_t dummyRecord = 0;
      rayGen = vknRayGenCreate(vkn,getModule("traceRays"),"traceRays",
                               sizeof(dummyRecord));
      vknRayGenSetData(rayGen,&dummyRecord);
      missProg = vknMissProgCreate(vkn,getModule("miss"),"miss",
                                   sizeof(dummyRecord));
      vknMissProgSetData(missProg,&dummyRecord);
      syncPipeline();
    }

    // ==================================================================
    // memory
    // ==================================================================

    void *VulkanContext::alloc(size_t numBytes, const void *initData)
    {
      if (numBytes == 0) return nullptr;
      Lock lock(mutex);
      // readBack() copies entire words
      const size_t paddedSize = (numBytes+3) & ~size_t(3);
      Allocation alloc;
      alloc.numBytes = numBytes;
      alloc.buffer   = vknDeviceBufferCreate(vkn,paddedSize,nullptr);
      if (!alloc.buffer)
        throw std::runtime_error
          ("#barney.vulkan: could not allocate "
           +std::to_string(numBytes)+" bytes of device memory");
      alloc.begin    = (uint64_t)vknBufferGetPointer(alloc.buffer);
      allocations[alloc.begin] = alloc;
      if (initData) copy((void *)alloc.begin,initData,numBytes);
      return (void *)alloc.begin;
    }

    void VulkanContext::free(void *ptr)
    {
      if (!ptr) return;
      Lock lock(mutex);
      auto it = allocations.find((uint64_t)ptr);
      if (it == allocations.end())
        throw std::runtime_error
          ("#barney.vulkan: trying to free an invalid device address");
      vknBufferDestroy(it->second.buffer);
      allocations.erase(it);
    }

    const VulkanContext::Allocation *
    VulkanContext::findAllocation(const void *ptr) const
    {
      const uint64_t addr = (uint64_t)ptr;
      auto it = allocations.upper_bound(addr);
      if (it == allocations.begin()) return nullptr;
      --it;
      const Allocation &alloc = it->second;
      return (addr < alloc.begin + alloc.numBytes) ? &alloc : nullptr;
    }

    static size_t checkedOffset(const VulkanContext::Allocation *alloc,
                                const void *ptr, size_t numBytes)
    {
      const size_t ofs = (uint64_t)ptr - alloc->begin;
      if (numBytes > alloc->numBytes - ofs)
        throw std::runtime_error
          ("#barney.vulkan: access beyond end of device buffer");
      return ofs;
    }

    void VulkanContext::copy(void *dst, const void *src, size_t numBytes)
    {
      if (numBytes == 0 || dst == src) return;
      Lock lock(mutex);
      const Allocation *dstAlloc = findAllocation(dst);
      const Allocation *srcAlloc = findAllocation(src);
      const size_t dstOfs = dstAlloc ? checkedOffset(dstAlloc,dst,numBytes) : 0;
      const size_t srcOfs = srcAlloc ? checkedOffset(srcAlloc,src,numBytes) : 0;

      const bool wordAligned
        = (((uint64_t)dst | (uint64_t)src | numBytes) & 3) == 0;
      if (dstAlloc && srcAlloc && dstAlloc != srcAlloc
          && wordAligned && numBytes >= MIN_DEVICE_COPY
          && numBytes/4 <= 0x7fffffffu) {
        CopyWordsArgs args
          = { (uint64_t)dst, (uint64_t)src, uint32_t(numBytes/4) };
        launchKernel("rtcCopyWords",
                     vec3ui(divRoundUp(args.numWords,1024u),1,1),
                     vec3ui(1024,1,1),
                     &args,sizeof(args));
        return;
      }

      if (srcAlloc && !dstAlloc && numBytes >= MIN_STAGED_READ) {
        readBack((uint8_t *)dst,srcAlloc,srcOfs,numBytes);
        return;
      }

      uint8_t *d = (uint8_t *)dst;
      if (dstAlloc)
        d = (uint8_t *)vknBufferMap(dstAlloc->buffer) + dstOfs;
      const uint8_t *s = (const uint8_t *)src;
      if (srcAlloc)
        // vulkanite doesn't allow for mapping the same buffer twice
        s = (srcAlloc == dstAlloc)
          ? d - dstOfs + srcOfs
          : (const uint8_t *)vknBufferMap(srcAlloc->buffer) + srcOfs;
      memmove(d,s,numBytes);
      if (srcAlloc && srcAlloc != dstAlloc) vknBufferUnmap(srcAlloc->buffer);
      if (dstAlloc) vknBufferUnmap(dstAlloc->buffer);
    }

    void VulkanContext::readBack(uint8_t *dst,
                                 const Allocation *src,
                                 size_t offset,
                                 size_t numBytes)
    {
      while (numBytes > 0) {
        // the kernel can only copy entire words
        const size_t skip = offset & 3;
        const size_t chunkSize
          = std::min(numBytes,size_t(MAX_STAGING_SIZE)-skip);
        const size_t stagedSize = (skip+chunkSize+3) & ~size_t(3);
        if (stagingCapacity < stagedSize) {
          if (staging) vknBufferDestroy(staging);
          stagingCapacity = 0;
          staging = vknHostPinnedBufferCreate(vkn,stagedSize,nullptr);
          if (!staging)
            throw std::runtime_error
              ("#barney.vulkan: could not allocate staging buffer");
          stagingCapacity = stagedSize;
        }

        CopyWordsArgs args;
        args.dst      = (uint64_t)vknBufferGetPointer(staging);
        args.src      = src->begin + offset - skip;
        args.numWords = uint32_t(stagedSize/4);
        launchKernel("rtcCopyWords",
                     vec3ui(divRoundUp(args.numWords,1024u),1,1),
                     vec3ui(1024,1,1),
                     &args,sizeof(args));
        memcpy(dst,(const uint8_t *)vknBufferMap(staging)+skip,chunkSize);
        vknBufferUnmap(staging);

        dst      += chunkSize;
        offset   += chunkSize;
        numBytes -= chunkSize;
      }
    }

    void VulkanContext::memset(void *dst, int value, size_t numBytes)
    {
      if (numBytes == 0) return;
      Lock lock(mutex);
      const Allocation *alloc = findAllocation(dst);
      if (!alloc) { ::memset(dst,value,numBytes); return; }
      const size_t ofs = checkedOffset(alloc,dst,numBytes);

      const bool wordAligned = (((uint64_t)dst | numBytes) & 3) == 0;
      if (wordAligned && numBytes >= MIN_DEVICE_COPY
          && numBytes/4 <= 0x7fffffffu) {
        struct {
          void    *dst;
          uint32_t numWords;
          uint32_t value;
        } args = { dst, uint32_t(numBytes/4), uint32_t(value & 0xff)*0x01010101u };
        launchKernel("rtcSetWords",
                     vec3ui(divRoundUp(args.numWords,1024u),1,1),
                     vec3ui(1024,1,1),
                     &args,sizeof(args));
        return;
      }
      ::memset((uint8_t *)vknBufferMap(alloc->buffer)+ofs,value,numBytes);
      vknBufferUnmap(alloc->buffer);
    }

    void VulkanContext::uploadArgs(void *&buffer, size_t &capacity,
                             const void *data, size_t numBytes)
    {
      if (capacity < numBytes || !buffer) {
        free(buffer);
        capacity = std::max(numBytes,size_t(1024));
        buffer   = alloc(capacity);
      }
      if (numBytes) copy(buffer,data,numBytes);
    }

    // ==================================================================
    // compute
    // ==================================================================

    bool VulkanContext::hasEntryPoint(const std::string &entryPoint) const
    { return entryPoints.find(entryPoint) != entryPoints.end(); }

    VKNShaderModule VulkanContext::getModule(const std::string &entryPoint)
    {
      auto it = entryPoints.find(entryPoint);
      if (it == entryPoints.end())
        throw std::runtime_error
          ("#barney.vulkan: there is no slang implementation of '"
           +entryPoint+"' (this feature is not supported on the vulkan backend)");
      const DeviceModule *module = it->second.module;
      VKNShaderModule &loaded = loadedModules[module];
      if (!loaded) {
        loaded = vknShaderModuleCreate(vkn,module->begin,module->size);
        if (!loaded)
          throw std::runtime_error
            (std::string("#barney.vulkan: could not create shader module ")
             +module->name);
      }
      return loaded;
    }

    VKNCompute VulkanContext::getKernel(const std::string &kernelName)
    {
      VKNCompute &kernel = kernels[kernelName];
      if (!kernel) {
        kernel = vknComputeCreate(vkn,getModule(kernelName),kernelName.c_str(),
                                  sizeof(ComputeLaunchConstants));
        if (!kernel)
          throw std::runtime_error
            ("#barney.vulkan: could not create compute kernel '"
             +kernelName+"'");
      }
      return kernel;
    }

    void VulkanContext::launchKernel(const std::string &kernelName,
                               vec3ui numBlocks,
                               vec3ui blockSize,
                               const void *args,
                               size_t sizeOfArgs)
    {
      const uint64_t numThreads
        = uint64_t(numBlocks.x)*numBlocks.y*numBlocks.z
        * uint64_t(blockSize.x)*blockSize.y*blockSize.z;
      if (numThreads == 0) return;
      if (numThreads > 0xffffffffull - WORKGROUP_SIZE*uint64_t(MAX_GROUPS_X))
        throw std::runtime_error
          ("#barney.vulkan: launch of kernel '"+kernelName+"' is too large");

      Lock lock(mutex);
      VKNCompute kernel = getKernel(kernelName);
      uploadArgs(kernelArgs,kernelArgsCapacity,args,sizeOfArgs);

      const uint32_t numGroups
        = uint32_t((numThreads + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE);
      const uint32_t numGroupsX = std::min(numGroups,uint32_t(MAX_GROUPS_X));
      const uint32_t numGroupsY = divRoundUp(numGroups,numGroupsX);
      if (numGroupsY > MAX_GROUPS_Y)
        throw std::runtime_error
          ("#barney.vulkan: launch of kernel '"+kernelName+"' is too large");

      ComputeLaunchConstants constants;
      constants.args       = (uint64_t)kernelArgs;
      constants.numBlocks  = numBlocks;
      constants.blockSize  = blockSize;
      constants.numGroupsX = numGroupsX;
      constants.pad        = 0;
      vknComputeLaunch(kernel,numGroupsX,numGroupsY,1,&constants);
    }

    // ==================================================================
    // ray tracing
    // ==================================================================

    VKNGeomType VulkanContext::getGeomType(const std::string &typeName,
                                     VKNGeomKind kind,
                                     bool has_ah, bool has_ch)
    {
      Lock lock(mutex);
      // vulkanite cannot free geometry types, so re-use them across
      // barney devices.
      VKNGeomType &gt = geomTypes[typeName];
      if (gt) return gt;

      gt = vknGeomTypeCreate(vkn,kind,sizeof(HitGroupRecord));
      if (kind == VKN_GEOM_USER) {
        const std::string bounds = typeName+"_bounds";
        const std::string isec   = typeName+"_intersect";
        vknGeomTypeSetBoundsProg(gt,getModule(bounds),bounds.c_str());
        vknGeomTypeSetIntersectProg(gt,getModule(isec),isec.c_str());
      }
      // some of barney's types claim to have programs that are actually
      // empty, so on slang side those may not exist.
      const std::string ah = typeName+"_anyHit";
      if (has_ah && hasEntryPoint(ah))
        vknGeomTypeSetAnyHit(gt,getModule(ah),ah.c_str());
      const std::string ch = typeName+"_closestHit";
      if (has_ch && hasEntryPoint(ch))
        vknGeomTypeSetClosestHit(gt,getModule(ch),ch.c_str());
      pipelineDirty = true;
      return gt;
    }

    void VulkanContext::syncPipeline()
    {
      Lock lock(mutex);
      if (!pipelineDirty) return;
      vknBuildPipeline(vkn);
      pipelineDirty = false;
      // SBT contains handles of the programs in the pipeline
      sbtDirty = true;
    }

    void VulkanContext::syncSBT()
    {
      Lock lock(mutex);
      syncPipeline();
      if (!sbtDirty) return;
      vknBuildSBT(vkn);
      sbtDirty = false;
    }

    void VulkanContext::launchRays(vec2i launchDims,
                             const void *params,
                             size_t sizeOfParams)
    {
      if (launchDims.x <= 0 || launchDims.y <= 0) return;
      Lock lock(mutex);
      syncSBT();
      uploadArgs(launchParams,launchParamsCapacity,params,sizeOfParams);
      TraceLaunchConstants constants = {};
      constants.launchParams = (uint64_t)launchParams;
      vknRayGenLaunch2D(rayGen,missProg,launchDims.x,launchDims.y,&constants);
    }

  }
}
