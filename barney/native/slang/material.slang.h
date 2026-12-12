// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#pragma once

/*! \file native/slang/material.slang.h Slang equivalent of
    native/render/{HitAttributes,GeometryAttributes,TypedRead,Sampler}.h
    and
    native/material/{HostMaterial,AnariMatte,AnariPBR,DeviceMaterial}.h.

    Device data structs MUST have the same memory layout as their C++
    counterparts. Since materials and samplers are large, we always pass
    them by pointer to avoid loading all of their members */

#include "native/slang/ray.slang.h"
#include "rtcore/vulkan/slang/texture.slang.h"

// ------------------------------------------------------------------
// typed reads
// ------------------------------------------------------------------

/*! MUST match the BNDataType enum in barney.h */
static const int BN_FLOAT32              = 180;
static const int BN_FLOAT32_VEC2         = 181;
static const int BN_FLOAT32_VEC3         = 182;
static const int BN_FLOAT32_VEC4         = 183;
static const int BN_UFIXED8              = 300;
static const int BN_UFIXED8_VEC2         = 301;
static const int BN_UFIXED8_RGBA         = 302;
static const int BN_UFIXED8_RGBA_SRGB    = 303;
static const int BN_UFIXED16             = 304;
static const int BN_UFIXED16_VEC2        = 305;
static const int BN_FLOAT16              = 306;
static const int BN_FLOAT16_VEC2         = 307;
static const int BN_FLOAT16_VEC3         = 308;
static const int BN_FLOAT16_VEC4         = 309;

/*! size < 0 means "unknown length" (no bounds check). Out-of-range
    indices return (0,0,0,0) - same as an unrecognized type. */
vec4f typedRead(uint64_t ptr, int type, int i, int size)
{
  if (ptr == 0 || i < 0 || (size >= 0 && i >= size))
    return vec4f(0.f);
  switch (type) {
  case BN_FLOAT32:
    return vec4f(((float *)ptr)[i],0.f,0.f,1.f);
  case BN_FLOAT32_VEC2: {
    float *p = (float *)ptr + 2*int64_t(i);
    return vec4f(p[0],p[1],0.f,1.f);
  }
  case BN_FLOAT32_VEC3: {
    float *p = (float *)ptr + 3*int64_t(i);
    return vec4f(p[0],p[1],p[2],1.f);
  }
  case BN_FLOAT32_VEC4: {
    float *p = (float *)ptr + 4*int64_t(i);
    return vec4f(p[0],p[1],p[2],p[3]);
  }
  case BN_UFIXED8:
    return vec4f(((uint8_t *)ptr)[i] * (1.f/255.f),0.f,0.f,1.f);
  case BN_UFIXED8_VEC2: {
    uint8_t *p = (uint8_t *)ptr + 2*int64_t(i);
    return vec4f(p[0] * (1.f/255.f),p[1] * (1.f/255.f),0.f,1.f);
  }
  case BN_UFIXED8_RGBA: {
    uint8_t *p = (uint8_t *)ptr + 4*int64_t(i);
    return vec4f(p[0],p[1],p[2],p[3]) * (1.f/255.f);
  }
  case BN_UFIXED16:
    return vec4f(((uint16_t *)ptr)[i] * (1.f/65535.f),0.f,0.f,1.f);
  case BN_UFIXED16_VEC2: {
    uint16_t *p = (uint16_t *)ptr + 2*int64_t(i);
    return vec4f(p[0] * (1.f/65535.f),p[1] * (1.f/65535.f),0.f,1.f);
  }
  case BN_FLOAT16:
    return vec4f(f16tof32(uint(((uint16_t *)ptr)[i])),0.f,0.f,1.f);
  case BN_FLOAT16_VEC2: {
    uint16_t *p = (uint16_t *)ptr + 2*int64_t(i);
    return vec4f(f16tof32(uint(p[0])),f16tof32(uint(p[1])),0.f,1.f);
  }
  case BN_FLOAT16_VEC3: {
    uint16_t *p = (uint16_t *)ptr + 3*int64_t(i);
    return vec4f(f16tof32(uint(p[0])),f16tof32(uint(p[1])),
                 f16tof32(uint(p[2])),1.f);
  }
  case BN_FLOAT16_VEC4: {
    uint16_t *p = (uint16_t *)ptr + 4*int64_t(i);
    return vec4f(f16tof32(uint(p[0])),f16tof32(uint(p[1])),
                 f16tof32(uint(p[2])),f16tof32(uint(p[3])));
  }
  default:
    return vec4f(0.f);
  }
}

// ------------------------------------------------------------------
// attributes
// ------------------------------------------------------------------

static const int numAttributes = 4;

/*! MUST match AttributeKind */
static const int ATTRIBUTE_KIND_NONE = 0;
static const int ATTRIBUTE_0         = 1;
static const int ATTRIBUTE_1         = 2;
static const int ATTRIBUTE_2         = 3;
static const int ATTRIBUTE_3         = 4;
static const int COLOR               = 5;
static const int WORLD_POSITION      = 6;
static const int WORLD_NORMAL        = 7;
static const int OBJECT_POSITION     = 8;
static const int OBJECT_NORMAL       = 9;
static const int PRIMITIVE_ID        = 10;

/*! only lives on the device, doesn't have to match anything */
struct HitAttributes {
  vec4f color;
  vec4f attribute[numAttributes];
  vec3f worldPosition;
  vec3f objectPosition;
  vec3f worldShadingNormal;
  vec3f worldGeometricNormal;
  vec4f objectNormal;
  vec4f objectTangent;
  vec4f worldTangent;
  int   primID;
  int   instID;
  float t;

  static HitAttributes create()
  {
    HitAttributes hit = {};
    hit.color = vec4f(0.f,0.f,0.f,1.f);
    for (int i=0;i<numAttributes;i++)
      hit.attribute[i] = vec4f(0.f,0.f,0.f,1.f);
    return hit;
  }

  vec4f get(int which)
  {
    switch (which) {
    case ATTRIBUTE_0:     return attribute[0];
    case ATTRIBUTE_1:     return attribute[1];
    case ATTRIBUTE_2:     return attribute[2];
    case ATTRIBUTE_3:     return attribute[3];
    case COLOR:           return color;
    case WORLD_POSITION:  return vec4f(worldPosition,1.f);
    case OBJECT_POSITION: return vec4f(objectPosition,1.f);
    default:              return vec4f(0.f,0.f,0.f,1.f);
    }
  }
};

/*! MUST match GeometryAttribute::Scope */
static const int SCOPE_INVALID      = 0;
static const int SCOPE_CONSTANT     = 1;
static const int SCOPE_PER_PRIM     = 2;
static const int SCOPE_PER_VERTEX   = 3;
static const int SCOPE_FACE_VARYING = 4;

/*! AttributeArray::DD */
struct AttributeArray {
  uint64_t ptr;
  int      type;
  int      size;
  vec4f valueAt(int i) { return typedRead(ptr,type,i,size); }
};

/*! GeometryAttribute::DD */
struct GeometryAttribute {
  vec4f          value;
  AttributeArray fromArray;
  int            scope;
  int            _pad;
};

/*! GeometryAttributes::DD */
struct GeometryAttributes {
  GeometryAttribute attribute[numAttributes];
  GeometryAttribute colorAttribute;
  GeometryAttribute normalAttribute;
  GeometryAttribute tangentAttribute;
};

// ------------------------------------------------------------------
// samplers
// ------------------------------------------------------------------

struct AttributeTransform {
  vec4f mat_x;
  vec4f mat_y;
  vec4f mat_z;
  vec4f mat_w;
  vec4f offset;
};

vec4f applyTransform(AttributeTransform *xfm, vec4f v)
{
  return xfm->offset
    + v.x * xfm->mat_x
    + v.y * xfm->mat_y
    + v.z * xfm->mat_z
    + v.w * xfm->mat_w;
}

/*! MUST match Sampler::Type */
static const int SAMPLER_INVALID   = 0;
static const int SAMPLER_TRANSFORM = 1;
static const int SAMPLER_IMAGE1D   = 2;
static const int SAMPLER_IMAGE2D   = 3;
static const int SAMPLER_IMAGE3D   = 4;
static const int SAMPLER_PRIMITIVE = 5;

/*! Sampler::DD */
struct Sampler {
  AttributeTransform inTransform;
  TextureObject      texture;
  uint8_t            numChannels;
  uint64_t           arrayData;
  int                arrayOffset;
  int                arraySize;
  int                arrayType;
  uint8_t            type;
  uint8_t            inAttribute;
  AttributeTransform outTransform;
};

vec4f evalSampler(Sampler *sampler, HitAttributes inputs)
{
  const int type = sampler->type;
  if (type == SAMPLER_PRIMITIVE) {
    if (sampler->arrayData == 0)
      return vec4f(0.f,0.f,0.f,1.f);
    return typedRead(sampler->arrayData,sampler->arrayType,
                     sampler->arrayOffset+inputs.primID,
                     sampler->arraySize);
  }
  const vec4f in_ = inputs.get(sampler->inAttribute);
  if (type == SAMPLER_TRANSFORM)
    return applyTransform(&sampler->outTransform,in_);

  const vec4f coord = applyTransform(&sampler->inTransform,in_);
  vec4f fromTex;
  if (type == SAMPLER_IMAGE1D)
    fromTex = tex1D(sampler->texture,coord.x);
  else if (type == SAMPLER_IMAGE2D)
    fromTex = tex2D(sampler->texture,coord.x,coord.y);
  else if (type == SAMPLER_IMAGE3D)
    fromTex = tex3D(sampler->texture,coord.x,coord.y,coord.z);
  else
    return vec4f(1.f,0.f,0.f,1.f);

  const int numChannels = sampler->numChannels;
  if (numChannels <= 1) fromTex.y = 0.f;
  if (numChannels <= 2) fromTex.z = 0.f;
  if (numChannels <= 3) fromTex.w = 1.f;
  return applyTransform(&sampler->outTransform,fromTex);
}

// ------------------------------------------------------------------
// materials
// ------------------------------------------------------------------

/*! MUST match PossiblyMappedParameter::Type */
static const int PARAM_INVALID   = 0;
static const int PARAM_VALUE     = 1;
static const int PARAM_ATTRIBUTE = 2;
static const int PARAM_SAMPLER   = 3;

/*! PossiblyMappedParameter::DD */
struct PossiblyMappedParameter {
  int  type;
  /*! a union of either a float4, an attribute, or a sampler ID */
  uint data[4];
};

vec4f evalParameter(PossiblyMappedParameter *param,
                    HitAttributes hitData,
                    Sampler *samplers)
{
  switch (param->type) {
  case PARAM_VALUE: {
    const vec4f value = vec4f(asfloat(param->data[0]),
                              asfloat(param->data[1]),
                              asfloat(param->data[2]),
                              asfloat(param->data[3]));
    return isNaN(value.x) ? vec4f(0.f,0.f,0.f,1.f) : value;
  }
  case PARAM_ATTRIBUTE:
    return hitData.get(int(param->data[0]));
  case PARAM_SAMPLER:
    return evalSampler(samplers+int(param->data[0]),hitData);
  default:
    return vec4f(0.f,0.f,0.f,1.f);
  }
}

/*! MUST match AlphaMode */
static const int ALPHA_MODE_OPAQUE = 0;
static const int ALPHA_MODE_MASK   = 1;
static const int ALPHA_MODE_BLEND  = 2;

/*! MUST match DeviceMaterial::Type */
static const int MATERIAL_INVALID    = 0;
static const int MATERIAL_AnariMatte = 1;
static const int MATERIAL_AnariPBR   = 2;

/*! the order of parameters in AnariMatte::DD */
static const int MATTE_color   = 0;
static const int MATTE_opacity = 1;

/*! the order of parameters in AnariPBR::DD */
static const int PBR_baseColor            =  0;
static const int PBR_metallic             =  1;
static const int PBR_opacity              =  2;
static const int PBR_roughness            =  3;
static const int PBR_transmission         =  4;
static const int PBR_ior                  =  5;
static const int PBR_emission             =  6;
static const int PBR_normal               =  7;
static const int PBR_occlusion            =  8;
static const int PBR_specular             =  9;
static const int PBR_specularColor        = 10;
static const int PBR_clearcoat            = 11;
static const int PBR_clearcoatRoughness   = 12;
static const int PBR_clearcoatNormal      = 13;
static const int PBR_thickness            = 14;
static const int PBR_attenuationDistance  = 15;
static const int PBR_attenuationColor     = 16;
static const int PBR_sheenColor           = 17;
static const int PBR_sheenRoughness       = 18;
static const int PBR_iridescence          = 19;
static const int PBR_iridescenceIor       = 20;
static const int PBR_iridescenceThickness = 21;
static const int PBR_numParameters        = 22;

struct DeviceMaterial {
  int   type;
  int   alphaMode;
  float alphaCutoff;
  /*! a union of AnariPBR::DD and AnariMatte::DD, both of which are just
      lists of parameters */
  PossiblyMappedParameter params[PBR_numParameters];
};

bool usesTangentFrame(DeviceMaterial *material)
{
  return material->type == MATERIAL_AnariPBR
    && (material->params[PBR_normal].type == PARAM_SAMPLER ||
        material->params[PBR_clearcoatNormal].type == PARAM_SAMPLER);
}

PackedBSDF createBSDF(DeviceMaterial *material,
                      HitAttributes hitData,
                      Sampler *samplers)
{
  if (material->type == MATERIAL_AnariMatte)
    return PackedBSDF.makeLambertian
      (evalParameter(&material->params[MATTE_color],hitData,samplers).xyz);
  if (material->type != MATERIAL_AnariPBR)
    return PackedBSDF.invalid();

  // evaluate in a loop, so the - rather large - code for evaluating a
  // parameter exists only once
  vec4f value[PBR_numParameters];
  for (int i=0;i<PBR_numParameters;i++)
    value[i] = (i == PBR_opacity)
      ? vec4f(0.f)
      : evalParameter(&material->params[i],hitData,samplers);

  PhysicallyBased bsdf;
  bsdf.baseColor = value[PBR_baseColor].xyz;

  // map both lobes independently around the interpolated shading frame
  const vec3f shadingNormal = normalize(hitData.worldShadingNormal);
  vec3f normals[2];
  const int whichNormal[2] = { PBR_normal, PBR_clearcoatNormal };
  for (int i=0;i<2;i++) {
    const vec3f n = value[whichNormal[i]].xyz;
    if (material->params[whichNormal[i]].type == PARAM_SAMPLER)
      normals[i] = applyNormalMap(n,shadingNormal,hitData.worldTangent);
    else
      normals[i] = (dot(n,n) > 0.f) ? normalize(n) : shadingNormal;
  }
  bsdf.normal               = normals[0];
  bsdf.clearcoatNormal      = normals[1];
  bsdf.metallic             = value[PBR_metallic].x;
  bsdf.roughness            = value[PBR_roughness].x;
  bsdf.transmission         = value[PBR_transmission].x;
  bsdf.ior                  = max(value[PBR_ior].x,1e-3f);
  bsdf.emissive             = value[PBR_emission].xyz;
  bsdf.occlusion            = value[PBR_occlusion].x;
  bsdf.specular             = value[PBR_specular].x;
  bsdf.specularColor        = value[PBR_specularColor].xyz;
  bsdf.clearcoat            = value[PBR_clearcoat].x;
  bsdf.clearcoatRoughness   = value[PBR_clearcoatRoughness].x;
  bsdf.thickness            = value[PBR_thickness].x;
  bsdf.attenuationDistance  = value[PBR_attenuationDistance].x;
  bsdf.attenuationColor     = value[PBR_attenuationColor].xyz;
  bsdf.sheenColor           = value[PBR_sheenColor].xyz;
  bsdf.sheenRoughness       = value[PBR_sheenRoughness].x;
  bsdf.iridescence          = value[PBR_iridescence].x;
  bsdf.iridescenceIor       = value[PBR_iridescenceIor].x;
  bsdf.iridescenceThickness = value[PBR_iridescenceThickness].x;
  return PackedBSDF.makePhysicallyBased(bsdf);
}

float getOpacity(DeviceMaterial *material,
                 HitAttributes hitData,
                 Sampler *samplers)
{
  int baseColor, opacity;
  if (material->type == MATERIAL_AnariMatte) {
    baseColor = MATTE_color;
    opacity   = MATTE_opacity;
  } else if (material->type == MATERIAL_AnariPBR) {
    baseColor = PBR_baseColor;
    opacity   = PBR_opacity;
  } else
    return 1.f;
  return evalParameter(&material->params[baseColor],hitData,samplers).w
    *    evalParameter(&material->params[opacity],hitData,samplers).x;
}

/*! probability for a hit on this material to get accepted */
float getCoverage(DeviceMaterial *material,
                  HitAttributes hitData,
                  Sampler *samplers)
{
  const int alphaMode = material->alphaMode;
  if (alphaMode == ALPHA_MODE_OPAQUE)
    return 1.f;
  const float opacity = getOpacity(material,hitData,samplers);
  if (alphaMode == ALPHA_MODE_MASK)
    return (opacity < material->alphaCutoff) ? 0.f : 1.f;
  return clamp(opacity,0.f,1.f);
}

/*! evaluate the material, and store the hit in the given ray */
void setMaterialHit(DeviceMaterial *material,
                    Ray *ray,
                    HitAttributes hitData,
                    Sampler *samplers)
{
  setHit(ray,hitData.worldPosition,hitData.worldShadingNormal,hitData.t,
         createBSDF(material,hitData,samplers),
         hitData.worldGeometricNormal);
}
