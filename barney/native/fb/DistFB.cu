// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "barney/native/fb/DistFB.h"
#include "barney/native/MPIContext.h"
#include "barney/native/common/math.h"
#if BARNEY_HAVE_NCCL
# include <nccl.h>
#endif
#include <functional>

namespace BARNEY_NS {
  namespace native {

    RTC_IMPORT_COMPUTE1D(compressTiles);
    RTC_IMPORT_COMPUTE1D(unpackTiles);

    inline __rtc_device float from_8bit(uint8_t v) {
      return float(v) * (1.f/255.f);
    }
  
    inline __rtc_device vec4f from_8bit(uint32_t v) {
      return vec4f(from_8bit(uint8_t((v >> 0)&0xff)),
                   from_8bit(uint8_t((v >> 8)&0xff)),
                   from_8bit(uint8_t((v >> 16)&0xff)),
                   from_8bit(uint8_t((v >> 24)&0xff)));
    }
  
    struct UnpackTiles {
      vec2i numPixels;
      void                 *out_rgba;
      BNDataType            colorChannelFormat;
      vec3f                *out_normal;
      CompressedColorTile  *in_color;
      CompressedNormalTile *in_normal;
      TileDesc             *descs;
    
#if RTC_DEVICE_CODE
      __rtc_device void run(const rtc::ComputeInterface &ci);
#endif
    };

#if RTC_DEVICE_CODE
    __rtc_device void UnpackTiles::run(const rtc::ComputeInterface &ci)
    {
      int tileIdx = ci.getBlockIdx().x;
      
      const CompressedColorTile  &colorTile  = in_color[tileIdx];
      const CompressedNormalTile &normalTile = in_normal[tileIdx];
      const TileDesc        desc = descs[tileIdx];
      
      int subIdx = ci.getThreadIdx().x;
      int iix = subIdx % tileSize;
      int iiy = subIdx / tileSize;
      int ix = desc.lower.x + iix;
      int iy = desc.lower.y + iiy;
      if (ix >= numPixels.x) return;
      if (iy >= numPixels.y) return;
      int idx = ix + numPixels.x*iy;
    
      uint32_t rgba8 = colorTile.rgba[subIdx];
      vec4f rgba = from_8bit(rgba8);
      float scale = float(colorTile.scale[subIdx]);
      rgba.x *= scale;
      rgba.y *= scale;
      rgba.z *= scale;

      if (colorChannelFormat == BN_FLOAT4) 
        ((vec4f*)out_rgba)[idx] = rgba;
      else if (colorChannelFormat == BN_UFIXED8_RGBA) 
        ((uint32_t*)out_rgba)[idx] = make_rgba(rgba);
      else if (colorChannelFormat == BN_UFIXED8_RGBA_SRGB) 
        ((uint32_t*)out_rgba)[idx] = make_rgba(linear_to_srgb(rgba));
      else
        // unsupported type!?
        ;

      // and write normal, too, if so required
      if (out_normal && in_normal) {
        vec3f normal = normalTile.normal[subIdx].get3f();
        out_normal[idx] = normal;
      }
    }
#endif
  
    struct CompressTiles {
      CompressedColorTile  *out_color;
      CompressedNormalTile *out_normal;
      AccumTile            *localTiles;
      float                 accumScale;
    
#if RTC_DEVICE_CODE
      __rtc_device void run(const rtc::ComputeInterface &ci);
#endif
    };

#if RTC_DEVICE_CODE
    __rtc_device void CompressTiles::run(const rtc::ComputeInterface &ci)
    {
      int pixelID = ci.getThreadIdx().x;
      int tileID  = ci.getBlockIdx().x;

      vec4f color = vec4f(localTiles[tileID].accum[pixelID])*accumScale;
      vec4f org = color;
      float scale = reduce_max((const vec3f&)color);
      (vec3f&)color *= 1.f/scale;
      out_color[tileID].scale[pixelID] = scale;
      out_color[tileID].rgba[pixelID]  = make_rgba(color);
      if (out_normal) {
        out_normal[tileID].normal[pixelID]
          .set(localTiles[tileID].normal[pixelID]);
      }
    }
#endif


    /*! owner gathers every GPU's tile array (owner GPU g's slice at
        recvBase + first[g], count[g] tiles). The owner's own GPUs copy
        device-to-device (Open MPI copies a GPU buffer sent to its own
        rank in 16-KB host-staged chunks); other ranks use NCCL when the
        context has a communicator (one GPU per rank: NCCL rank = world
        rank; no device buffer through MPI), else MPI. */
    template<typename T>
    static void gatherToOwner(MPIContext *context, DevGroup *devices,
                              bool isOwner, int owningRank,
                              const std::vector<int> &first,
                              const std::vector<int> &count, int numGPUs,
                              T *recvBase,
                              const std::function<const T *(Device *)> &src,
                              const std::function<int(Device *)> &srcCount)
    {
      auto &world = context->world;
      auto topo = context->topo;
      auto isMyGPU = [&](int g) { return topo->allDevices[g].worldRank == world.rank; };
      const bool ownerIsMe = isOwner;
      // own GPUs: local copies
      if (ownerIsMe && context->isActiveWorker)
        for (auto device : *devices) {
          const int n = srcCount(device);
          if (n) device->rtc->copy(recvBase + first[topo->myOffset + device->contextRank()],
                                   src(device),n*sizeof(T));
        }
#if BARNEY_HAVE_NCCL
      if (context->ncclComm) {
        ncclComm_t comm = (ncclComm_t)context->ncclComm;
        Device *dev = devices->get(0);
        SetActiveGPU forDuration(dev);
        auto check = [](ncclResult_t r) {
          if (r != ncclSuccess)
            throw std::runtime_error(std::string("NCCL error in DistFB: ")+ncclGetErrorString(r));
        };
        check(ncclGroupStart());
        if (isOwner)
          for (int g = 0; g < numGPUs; g++)
            if (!isMyGPU(g) && count[g])
              check(ncclRecv(recvBase + first[g],count[g]*sizeof(T),ncclUint8,
                             topo->allDevices[g].worldRank,comm,dev->rtc->stream));
        if (context->isActiveWorker && !ownerIsMe)
          for (auto device : *devices) {
            const int n = srcCount(device);
            if (n) check(ncclSend(src(device),n*sizeof(T),ncclUint8,owningRank,
                                  comm,device->rtc->stream));
          }
        check(ncclGroupEnd());
        dev->rtc->sync();
        return;
      }
#endif
      std::vector<MPI_Request> reqs;
      if (isOwner)
        for (int g = 0; g < numGPUs; g++) {
          if (isMyGPU(g)) continue;
          auto thisDev = &topo->allDevices[g];
          MPI_Request r;
          world.recv(thisDev->worldRank,thisDev->local,recvBase + first[g],count[g],r);
          reqs.push_back(r);
        }
      if (context->isActiveWorker && !ownerIsMe)
        for (auto device : *devices) {
          MPI_Request r;
          world.send(owningRank,device->contextRank(),src(device),srcCount(device),r);
          reqs.push_back(r);
        }
      for (auto &r : reqs) world.wait(r);
    }

    void DistFB::gatherMotionChannel()
    {
      gatherToOwner<MotionChannelTile>
        (context,devices.get(),isOwner,owningRank,
         ownerGather.firstTileOnGPU,ownerGather.numTilesOnGPU,ownerGather.numGPUs,
         isOwner ? gatheredTilesOnOwner.auxChannelTiles.motion : nullptr,
         [&](Device *d) -> const MotionChannelTile * { return getFor(d)->auxTiles.motion; },
         [&](Device *d) { return getFor(d)->numActiveTilesThisGPU; });
    }

    void DistFB::writeMotionChannel(void *stagingArea)
    {
      if (!isOwner) return;
      auto device = getDenoiserDevice();
      TiledFB::linearizeMotionTiles(device,
                                    stagingArea, numPixels,
                                    gatheredTilesOnOwner.auxChannelTiles.motion,
                                    gatheredTilesOnOwner.tileDescs,
                                    gatheredTilesOnOwner.numActiveTiles);
      device->sync();
    }
  
    
    /*! read one of the auxiliary (not color or normal) buffers into
      the given (device-writeable) staging area; this will at the
      least incur some reformatting from tiles to linear (if local
      node), possibly some gpu-gpu transfer (local node w/ more than
      one gpu) and possibly some mpi communication (distFB) */
    void DistFB::gatherAuxChannel(BNFrameBufferChannel channel)
    {
      auto pick = [channel](auto &tiles) -> AuxChannelTile * {
        switch(channel) {
        case BN_FB_DEPTH:  return tiles.depth;
        case BN_FB_PRIMID: return tiles.primID;
        case BN_FB_INSTID: return tiles.instID;
        case BN_FB_OBJID:  return tiles.objID;
        default:
          throw std::runtime_error("unsupported aux channel in sending aux!?");
        }
      };
      gatherToOwner<AuxChannelTile>
        (context,devices.get(),isOwner,owningRank,
         ownerGather.firstTileOnGPU,ownerGather.numTilesOnGPU,ownerGather.numGPUs,
         isOwner ? pick(gatheredTilesOnOwner.auxChannelTiles) : nullptr,
         [&](Device *d) -> const AuxChannelTile * { return pick(getFor(d)->auxTiles); },
         [&](Device *d) { return getFor(d)->numActiveTilesThisGPU; });
    }



    /*! read one of the auxiliary (not color or normal) buffers into
      the given (device-writeable) staging area; this will at the
      least incur some reformatting from tiles to linear (if local
      node), possibly some gpu-gpu transfer (local node w/ more than
      one gpu) and possibly some mpi communication (distFB) */
    void DistFB::writeAuxChannel(void *stagingArea,
                                 BNFrameBufferChannel channel)
    {
      if (!isOwner) return;

      AuxChannelTile *inTiles = 0;
      switch(channel) {
      case BN_FB_DEPTH:  inTiles = gatheredTilesOnOwner.auxChannelTiles.depth; break;
      case BN_FB_PRIMID: inTiles = gatheredTilesOnOwner.auxChannelTiles.primID; break;
      case BN_FB_INSTID: inTiles = gatheredTilesOnOwner.auxChannelTiles.instID; break;
      case BN_FB_OBJID:  inTiles = gatheredTilesOnOwner.auxChannelTiles.objID; break;
      default:
        throw std::runtime_error("writeauxchannel - invalid channel "
                                 +std::to_string((int)channel));
      };
    
      auto device = getDenoiserDevice();
      TiledFB::linearizeAuxTiles(device,
                                 stagingArea,numPixels,
                                 inTiles,
                                 gatheredTilesOnOwner.tileDescs,
                                 gatheredTilesOnOwner.numActiveTiles);
      device->sync();
    }
  
    /*! gather color (and optionally, if not null) linear normal, from
      all GPUs (and ranks). lienarColor and lienarNormal are
      device-writeable 2D linear arrays of numPixel size;
      linearcolor may be null. */
    void DistFB::gatherColorChannel(/*float4 or rgba8*/void *linearColor,
                                    BNDataType gatherType,
                                    vec3f *linearNormal)
    {
      // ------------------------------------------------------------------
      // gather all (packed) tiles from all clients
      // ------------------------------------------------------------------
      if (context->isActiveWorker) {
        /* worker: compress all local tiles (on all gpus) */
        for (auto device : *devices) {
          SetActiveGPU forDuration(device);
          auto tiledFB = getFor(device);
          auto pld = getPLD(device);
          float accumScale = 1.f/accumID;
          CompressTiles kernel = {
            pld->localSend.compressedColorTiles,
            pld->localSend.compressedNormalTiles,
            tiledFB->accumTiles,
            accumScale
          };
          pld->compressTiles->launch(tiledFB->numActiveTilesThisGPU,pixelsPerTile,&kernel);
        }
        for (auto device : *devices) device->sync();
      }
      gatherToOwner<CompressedColorTile>
        (context,devices.get(),isOwner,owningRank,
         ownerGather.firstTileOnGPU,ownerGather.numTilesOnGPU,ownerGather.numGPUs,
         isOwner ? gatheredTilesOnOwner.compressedColorTiles : nullptr,
         [&](Device *d) -> const CompressedColorTile * { return getPLD(d)->localSend.compressedColorTiles; },
         [&](Device *d) { return getFor(d)->numActiveTilesThisGPU; });
      if (needNormals)
        gatherToOwner<CompressedNormalTile>
          (context,devices.get(),isOwner,owningRank,
           ownerGather.firstTileOnGPU,ownerGather.numTilesOnGPU,ownerGather.numGPUs,
           isOwner ? gatheredTilesOnOwner.compressedNormalTiles : nullptr,
           [&](Device *d) -> const CompressedNormalTile * { return getPLD(d)->localSend.compressedNormalTiles; },
           [&](Device *d) { return getFor(d)->numActiveTilesThisGPU; });
    
      // ------------------------------------------------------------------
      // all (packed) tiles received; unpack (on owner only)
      // ------------------------------------------------------------------
      if (isOwner) {
        UnpackTiles args = {
          numPixels,
          linearColor,
          gatherType,
          linearNormal,
          gatheredTilesOnOwner.compressedColorTiles,
          gatheredTilesOnOwner.compressedNormalTiles,
          gatheredTilesOnOwner.tileDescs
        };
        auto device = getDenoiserDevice();
        SetActiveGPU forDuration(device);
        getPLD(device)->unpackTiles->launch(gatheredTilesOnOwner.numActiveTiles,
                                            pixelsPerTile,
                                            &args);
        device->sync();
      }
    }

  
    DistFB::DistFB(MPIContext *context,
                   const DevGroup::SP &devices)
      : FrameBuffer(context,
                    devices,
                    context->world.rank==0),
        context(context),
        isOwner(context->world.rank == owningRank)
        // ,
        //   ownerIsWorker(context->workerRankOfWorldRank[context->world.rank] != -1)
    {
      perLogical.resize(devices->numLogical);
      if (isOwner) {
        ownerGather.numGPUs = context->topo->allDevices.size();
        // ownerGather.numGPUs = context->numWorkers() * context->gpusPerWorker;
        ownerGather.numTilesOnGPU.resize(ownerGather.numGPUs);
      }
      else {
        ownerGather.numGPUs = context->topo->allDevices.size();
        // ownerGather.numGPUs = context->numWorkers() * context->gpusPerWorker;
        ownerGather.numTilesOnGPU.resize(0);
      }
      for (auto device : *devices) {
        PLD *pld = getPLD(device);
        pld->compressTiles = createCompute_compressTiles(device->rtc);
        pld->unpackTiles = createCompute_unpackTiles(device->rtc);
      }
    }

    DistFB::~DistFB()
    {
      freeChannelData();
      for (auto device : *devices) {
        PLD *pld = getPLD(device);
        delete pld->compressTiles;
        delete pld->unpackTiles;
      }
    }

    DistFB::PLD *DistFB::getPLD(Device *device) 
    {
      assert(device);
      assert(device->contextRank() >= 0);
      assert(device->contextRank() < perLogical.size());
      return &perLogical[device->contextRank()];
    }
  
    void DistFB::freeChannelData()
    {
      for (auto device : *devices) {
        SetActiveGPU forDuration(device);
      
        TiledFB *tiledFB = getFor(device);
        auto pld = getPLD(device);
        if (pld->localSend.compressedColorTiles) {
          device->rtc->freeMem(pld->localSend.compressedColorTiles);
          pld->localSend.compressedColorTiles = 0;
        }
        if (pld->localSend.compressedNormalTiles) {
          device->rtc->freeMem(pld->localSend.compressedNormalTiles);
          pld->localSend.compressedNormalTiles = 0;
        }
      }
      if (isOwner) {
        Device *device = getDenoiserDevice();
        SetActiveGPU forDuration(device);
        if (gatheredTilesOnOwner.auxChannelTiles.depth) {
          device->rtc->freeMem(gatheredTilesOnOwner.auxChannelTiles.depth);
          gatheredTilesOnOwner.auxChannelTiles.depth = 0;
        }
        if (gatheredTilesOnOwner.auxChannelTiles.primID) {
          device->rtc->freeMem(gatheredTilesOnOwner.auxChannelTiles.primID);
          gatheredTilesOnOwner.auxChannelTiles.primID = 0;
        }
        if (gatheredTilesOnOwner.auxChannelTiles.instID) {
          device->rtc->freeMem(gatheredTilesOnOwner.auxChannelTiles.instID);
          gatheredTilesOnOwner.auxChannelTiles.instID = 0;
        }
        if (gatheredTilesOnOwner.auxChannelTiles.objID) {
          device->rtc->freeMem(gatheredTilesOnOwner.auxChannelTiles.objID);
          gatheredTilesOnOwner.auxChannelTiles.objID = 0;
        }
        if (gatheredTilesOnOwner.auxChannelTiles.motion) {
          device->rtc->freeMem(gatheredTilesOnOwner.auxChannelTiles.motion);
          gatheredTilesOnOwner.auxChannelTiles.motion = 0;
        }
        if (gatheredTilesOnOwner.tileDescs) {
          device->rtc->freeMem(gatheredTilesOnOwner.tileDescs);
          gatheredTilesOnOwner.tileDescs = 0;
        }
        if (gatheredTilesOnOwner.compressedColorTiles) {
          device->rtc->freeMem(gatheredTilesOnOwner.compressedColorTiles);
          gatheredTilesOnOwner.compressedColorTiles = 0;
        }
        if (gatheredTilesOnOwner.compressedNormalTiles) {
          device->rtc->freeMem(gatheredTilesOnOwner.compressedNormalTiles);
          gatheredTilesOnOwner.compressedNormalTiles = 0;
        }
      }
    }



  
    void DistFB::resize(BNDataType colorFormat,
                        vec2i size,
                        uint32_t channels)
    {
      freeChannelData();
      
      FrameBuffer::resize(colorFormat, size, channels);

      // ------------------------------------------------------------------
      /* check if we need to have a normal channelf ro deonising (on
         owner), and communicate this to all workers */
      // ------------------------------------------------------------------
      if (isOwner) {
        this->needNormals = (denoiser != 0);
        context->world.bc_send(&this->needNormals,sizeof(this->needNormals));
      } else {
        context->world.bc_recv(&this->needNormals,sizeof(this->needNormals));
      }
    
      // ------------------------------------------------------------------
      /* allocate compressed tiles mem - one for each tiles in the
         corresponding tiledFB */
      // ------------------------------------------------------------------
      std::vector<int> tilesOnGPU(devices->numLogical);
      for (auto device : *devices) {
        SetActiveGPU forDuration(device);
      
        TiledFB *tiledFB = getFor(device);
        tilesOnGPU[device->contextRank()]
          = tiledFB->numActiveTilesThisGPU;
      
        auto pld = getPLD(device);
        pld->localSend.compressedColorTiles
          = (CompressedColorTile*)device->rtc->allocMem
          (tiledFB->numActiveTilesThisGPU*sizeof(CompressedColorTile));
        if (needNormals) 
          pld->localSend.compressedNormalTiles
            = (CompressedNormalTile*)device->rtc->allocMem
            (tiledFB->numActiveTilesThisGPU*sizeof(CompressedNormalTile));
      }
    
      std::vector<MPI_Request> recv_requests(ownerGather.numGPUs);
      std::vector<MPI_Request> send_requests(tilesOnGPU.size());
    
      // ------------------------------------------------------------------
      // trigger all sends and receives - for gpu tile count
      // ------------------------------------------------------------------
      if (isOwner) {
        for (int ggID = 0; ggID < ownerGather.numGPUs; ggID++) {
          auto thisDev = &context->topo->allDevices[ggID];
          context->world.recv(thisDev->worldRank,thisDev->local,
                              &ownerGather.numTilesOnGPU[ggID],1,
                              recv_requests[ggID]);
        }
      }

      if (context->isActiveWorker) {
        for (int localID=0;localID<tilesOnGPU.size();localID++) {
        
          TiledFB *tiledFB = getFor(context->devices->get(localID));
          context->world.send(owningRank,localID,
                              &tiledFB->numActiveTilesThisGPU,1,
                              send_requests[localID]);
        }
      }    

      // ------------------------------------------------------------------
      // and wait for those to complete
      // ------------------------------------------------------------------
      if (isOwner) {
        for (int ggID = 0; ggID < ownerGather.numGPUs; ggID++) 
          context->world.wait(recv_requests[ggID]);
      }
    
      if (context->isActiveWorker)
        for (int localID=0;localID<tilesOnGPU.size();localID++)
          context->world.wait(send_requests[localID]);    

      // ------------------------------------------------------------------
      // ------------------------------------------------------------------

      if (isOwner) {
        ownerGather.firstTileOnGPU.resize(ownerGather.numGPUs);
        int sumTiles = 0;
        for (int ggID = 0; ggID < ownerGather.numGPUs; ggID++) {
          ownerGather.firstTileOnGPU[ggID] = sumTiles;
          sumTiles += ownerGather.numTilesOnGPU[ggID];
        }
        gatheredTilesOnOwner.numActiveTiles = sumTiles;

        Device *frontDev = getDenoiserDevice();
      
        gatheredTilesOnOwner.compressedColorTiles
          = (CompressedColorTile *)frontDev->rtc->allocMem
          (sumTiles*sizeof(*gatheredTilesOnOwner.compressedColorTiles));

        if (denoiser)
          gatheredTilesOnOwner.compressedNormalTiles
            = (CompressedNormalTile *)frontDev->rtc->allocMem
            (sumTiles*sizeof(*gatheredTilesOnOwner.compressedNormalTiles));

        if (channels & BN_FB_DEPTH)
          gatheredTilesOnOwner.auxChannelTiles.depth
            = (AuxChannelTile*)frontDev->rtc->allocMem(sumTiles*sizeof(AuxChannelTile));
        if (channels & BN_FB_PRIMID)
          gatheredTilesOnOwner.auxChannelTiles.primID
            = (AuxChannelTile*)frontDev->rtc->allocMem(sumTiles*sizeof(AuxChannelTile));
        if (channels & BN_FB_INSTID)
          gatheredTilesOnOwner.auxChannelTiles.instID
            = (AuxChannelTile*)frontDev->rtc->allocMem(sumTiles*sizeof(AuxChannelTile));
        if (channels & BN_FB_OBJID)
          gatheredTilesOnOwner.auxChannelTiles.objID
            = (AuxChannelTile*)frontDev->rtc->allocMem(sumTiles*sizeof(AuxChannelTile));
        if (channels & BN_FB_MOTION)
          gatheredTilesOnOwner.auxChannelTiles.motion
            = (MotionChannelTile*)frontDev->rtc->allocMem(sumTiles*sizeof(MotionChannelTile));

        gatheredTilesOnOwner.tileDescs
          = (TileDesc *)frontDev->rtc->allocMem
          (sumTiles*sizeof(*gatheredTilesOnOwner.tileDescs));
      }
    
      // ------------------------------------------------------------------
      // gather the tile descriptors (device arrays)
      // ------------------------------------------------------------------
      gatherToOwner<TileDesc>
        (context,devices.get(),isOwner,owningRank,
         ownerGather.firstTileOnGPU,ownerGather.numTilesOnGPU,ownerGather.numGPUs,
         isOwner ? gatheredTilesOnOwner.tileDescs : nullptr,
         [&](Device *d) -> const TileDesc * { return getFor(d)->tileDescs; },
         [&](Device *d) { return getFor(d)->numActiveTilesThisGPU; });
    }
  
    RTC_EXPORT_COMPUTE1D(unpackTiles,UnpackTiles);
    RTC_EXPORT_COMPUTE1D(compressTiles,CompressTiles);
  }
}
