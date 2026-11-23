// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "native/DeviceGroup.h"
#include "native/common/half.h"
#include "native/render/HitIDs.h"
#include "native/Context.h"

namespace BARNEY_NS {
  namespace native {
  
    enum { tileSize = 32 };
    enum { pixelsPerTile = tileSize*tileSize };

    struct FrameBuffer;
  
    struct AuxChannelTile {
      union { uint32_t ui[pixelsPerTile]; float f[pixelsPerTile]; };
    };
    
    struct MotionChannelTile {
      vec2f mv[pixelsPerTile];
    };
  
  
    struct AccumTile {
      vec4f  accum[pixelsPerTile];
      vec3f  normal[pixelsPerTile];
    };

    struct AuxTiles {
      AuxChannelTile    *depth  = 0;
      AuxChannelTile    *primID = 0;
      AuxChannelTile    *instID = 0;
      AuxChannelTile    *objID  = 0;
      MotionChannelTile *motion = 0;
    };

    /*! describes the lower-left corner of each logical tile */
    struct TileDesc {
      vec2i lower;
    };
  
    struct TiledFB {
      typedef std::shared_ptr<TiledFB> SP;
      static SP create(Device *device,
                       /*! device for the gpu that the app
                         lives on, if different from current
                         GPU, and if no peer access is
                         available */
                       Device *appDevice,
                       FrameBuffer *owner);

      TiledFB(Device *device,
              /*! device on which the app runs and will do map(). if
                null, this will be ignored, and the tile finalization
                operations will just read from local device and write
                to final frame buffer (assuming peer access to this
                memory). If non null, the tiledFB will first copy
                tiles to appDevice, and then run tile conversion
                there. */
              Device *appDevice,
              FrameBuffer *owner);
      virtual ~TiledFB();

      void resize(uint32_t channels,
                  vec2i newSize);
      void free();

      /*! take this GPU's tiles, and write those tiles' color (and
        optionally normal) channels into the linear frame buffers
        provided. The linearColor is guaranteed to be non-null, and to
        be numPixels.x*numPixels.y vec4fs; linearNormal may be
        null. Linear buffers may live on another GPU, but are
        guaranteed to be on the same node. */
      void linearizeColorAndNormal(void  *linearColor,
                                   BNDataType format,
                                   vec3f *linearNormal,
                                   float  accumScale);

      /*! linearize given array's aux tiles, on given device. this can be
        used either for local GPUs on a single node, or on the owner
        after it reveived all worker tiles */
      static void linearizeAuxTiles(Device *device,
                                    void *linearOut,
                                    vec2i numPixels,
                                    AuxChannelTile *tilesIn,
                                    TileDesc       *descsIn,
                                    int numTiles);

      /*! motion-channel equivalent of linearizeAuxTiles - unpacks
        tiled vec2f motion vectors into a linear vec2f array */
      static void linearizeMotionTiles(Device *device,
                                       void *linearOut,
                                       vec2i numPixels,
                                       MotionChannelTile *tilesIn,
                                       TileDesc          *descsIn,
                                       int numTiles);
      
      /*! linearize _this gpu's_ channels */
      void linearizeAuxChannel(void *linearChannel,
                               BNFrameBufferChannel whichChannel);
    
      /*! number of (valid) pixels */
      vec2i numPixels       = { 0,0 };
    
      /*! number of tiles to cover the entire frame buffer; some on the
        right/bottom may be partly filled, and this particlar GPUs instance
        will only own some of those tiles */
      vec2i numTiles        = { 0, 0 };
    
      /*! number of tiles that ***this GPU*** owns */
      int   numActiveTilesThisGPU  = 0;
    
      /*! lower-left pixel coordinate for given tile ... */
      TileDesc          *tileDescs     = 0;
      /*! generateRays launch order: block b generates tile slot
          tileLaunchOrder[b] (slots sorted by the Morton code of their
          tile, so concurrent warps cover nearby screen regions); null
          = slot order */
      int               *tileLaunchOrder = 0;
      TileDesc          *appTileDescs  = 0;
      AccumTile         *accumTiles    = 0;
      AccumTile         *appAccumTiles = 0;
      AuxTiles           auxTiles;
      AuxTiles           appAuxTiles;
      /*! sRGB quantization thresholds (BARNEY_FAST_SRGB), on the device
          that runs the linearize kernel; lazily created */
      float             *d_srgbThr = 0;

    
      FrameBuffer *const owner;
      Device      *const device;
    
      /*! device on which the app runs and will do map(). if null, this
        will be ignored, and the tile finalization operations will just
        read from local device and write to final frame buffer (assuming
        peer access to this memory). If non null, the tiledFB will first
        copy tiles to appDevice, and then run tile conversion there. */
      Device      *const appDevice;
    };

  }
}
