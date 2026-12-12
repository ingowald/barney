// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#pragma once

/*! \file native/slang/bsdf.slang.h Slang equivalent of
    native/render/{ShadingInteraction,AdjustNormalForView}.h and
    native/packedBSDF/{PackedBSDF,Phase,Lambertian,PhysicallyBased}.h;
    see there - and doc/Scattering.md - for any explanations of what
    this is doing. Only real difference to the C++ version is that we do
    not have unions, so there is one struct for how BSDFs get stored in
    the ray (PackedBSDF), and another one for evaluating them (BSDF). */

#include "native/slang/math.slang.h"

/*! MUST match PackedBSDF::Type */
static const uint BSDF_INVALID         = 0;
static const uint BSDF_HGPhase         = 1;
static const uint BSDF_SimplePhase     = 2;
static const uint BSDF_Lambertian      = 3;
static const uint BSDF_PhysicallyBased = 4;

struct ShadingInteraction {
  vec3f geometricNormal;
  vec3f shadingNormal;
  vec3f wo;
  vec3f P;
  bool  insideMedium;

  vec3f orientShadingNormal(vec3f normal)
  { return dot(geometricNormal,shadingNormal) < 0.f ? -normal : normal; }
};

struct EvalRes {
  vec3f value;
  float pdf;
  float diffusePdf;

  static EvalRes zero() { EvalRes r = { vec3f(0.f), 0.f, 0.f }; return r; }
  static EvalRes create(vec3f value, float pdf)
  { EvalRes r = { value, pdf, 0.f }; return r; }
};

static const int SCATTER_INVALID  = 0;
static const int SCATTER_NONE     = 1;
static const int SCATTER_DIFFUSE  = 2;
static const int SCATTER_SPECULAR = 3;
static const int SCATTER_GLOSSY   = 4;
static const int SCATTER_VOLUME   = 5;

static const int EVENT_NONE         = 0;
static const int EVENT_REFLECTION   = 1;
static const int EVENT_TRANSMISSION = 2;
static const int EVENT_VOLUME       = 3;

struct ScatterResult {
  vec3f weight;
  vec3f dir;
  float pdf;
  float diffusePdf;
  float eta;
  bool  delta;
  int   event;
  int   type;

  static ScatterResult create()
  {
    ScatterResult s;
    s.weight     = vec3f(0.f);
    s.dir        = vec3f(0.f);
    s.pdf        = 0.f;
    s.diffusePdf = 0.f;
    s.eta        = 1.f;
    s.delta      = false;
    s.event      = EVENT_NONE;
    s.type       = SCATTER_INVALID;
    return s;
  }

  bool valid()
  {
    return event != EVENT_NONE
      && isFinite(dir.x) && isFinite(dir.y) && isFinite(dir.z)
      && dot(dir,dir) > 0.f
      && isFinite(weight.x) && isFinite(weight.y) && isFinite(weight.z)
      && (delta ? (pdf == 0.f) : (pdf > 0.f && isFinite(pdf)));
  }
};

vec3f adjustNormalForView(vec3f Ng, vec3f V, vec3f N)
{
  if (all(N == Ng))
    return N;
  const vec3f R = 2.f * dot(N,V) * N - V;
  const float VdotNg = max(dot(V,Ng),0.f);
  const float threshold = min(.9f*VdotNg,.01f);
  if (dot(Ng,R) >= threshold)
    return N;

  vec3f X = N - dot(N,Ng) * Ng;
  const float lengthX = length(X);
  if (!isFinite(lengthX) || lengthX <= 1e-7f)
    return N;
  X /= lengthX;
  const float VdotX = dot(V,X);
  const float a = VdotX*VdotX + VdotNg*VdotNg;
  if (a <= 1e-7f)
    return N;
  const float b = 2.f * (a + VdotNg*threshold);
  const float c = (threshold + VdotNg) * (threshold + VdotNg);
  const float root = sqrt(max(b*b - 4.f*a*c,0.f));
  const float Nz2 = .25f * (VdotX < 0.f ? b+root : b-root) / a;
  return X * sqrt(max(1.f-Nz2,0.f)) + Ng * sqrt(max(Nz2,0.f));
}

// ##################################################################
// phase functions
// ##################################################################

float hgPhase(float g, float cosTheta)
{
  if (abs(g) < 1e-3f)
    return ONE_OVER_FOUR_PI;
  const float g2 = g*g;
  const float denom = 1.f + g2 - 2.f*g*cosTheta;
  return ONE_OVER_FOUR_PI * (1.f - g2) / (denom * sqrt(denom));
}

vec3f sampleHGPhase(vec3f wi_in, float g, inout Random random)
{
  const float u0 = random.get();
  const float u1 = random.get();
  float cosTheta;
  if (abs(g) < 1e-3f)
    cosTheta = 1.f - 2.f*u0;
  else {
    const float sqrTerm = (1.f - g*g) / (1.f + g - 2.f*g*u0);
    cosTheta = (1.f + g*g - sqrTerm*sqrTerm) / (2.f * g);
  }
  const float sinTheta = sqrt(max(0.f, 1.f - cosTheta*cosTheta));
  const float phi = TWO_PI * u1;
  const vec3f local = vec3f(cos(phi)*sinTheta,sin(phi)*sinTheta,cosTheta);
  const vec3f w = normalize(wi_in);
  const vec3f u = (abs(w.x) > 0.1f)
    ? normalize(cross(vec3f(0.f,1.f,0.f),w))
    : normalize(cross(vec3f(1.f,0.f,0.f),w));
  const vec3f v = cross(w,u);
  return normalize(local.x*u + local.y*v + local.z*w);
}

// ##################################################################
// physically based
// ##################################################################

static const float CLEARCOAT_F0 = 0.04f;

float pow2(float v) { return v*v; }
vec3f pow2(vec3f v) { return v*v; }
float pow5(float v) { return pow2(pow2(v))*v; }
vec3f pow5(vec3f v) { return pow2(pow2(v))*v; }

vec3f applyNormalMap(vec3f tangentSpaceNormal, vec3f N)
{
  const linear3f f = frame(N);
  const vec3f result = normalize(xfmVector(f,tangentSpaceNormal));
  return (dot(result,result) > 1e-12f) ? result : N;
}

vec3f applyNormalMap(vec3f tangentSpaceNormal, vec3f N, vec4f worldTangent)
{
  if (worldTangent.w == 0.f)
    return applyNormalMap(tangentSpaceNormal,N);

  const vec3f T0 = worldTangent.xyz;
  const vec3f T  = T0 - N * dot(N,T0);
  if (dot(T,T) <= 1e-12f)
    return applyNormalMap(tangentSpaceNormal,N);
  const vec3f Tn = normalize(T);
  const vec3f B  = cross(N,Tn) * worldTangent.w;
  const vec3f result = normalize(tangentSpaceNormal.x * Tn
                                 + tangentSpaceNormal.y * B
                                 + tangentSpaceNormal.z * N);
  return (dot(result,result) > 1e-12f) ? result : N;
}

float smithLambdaGGX(float NdotX, float alpha2)
{
  const float safe = max(NdotX*NdotX,1e-12f);
  return .5f * (-1.f + sqrt(max(0.f,1.f + alpha2 * (1.f - safe) / safe)));
}

float ggxD(float NdotH, float alpha2)
{
  const float NdotH2 = min(NdotH*NdotH,1.f);
  const float denom = alpha2 * NdotH2 + (1.f - NdotH2);
  return alpha2 / (ONE_PI * denom * denom);
}

vec3f sampleGGXVNDF(vec3f Ve, float alpha, float u1, float u2)
{
  const vec3f Vh = normalize(vec3f(alpha*Ve.x,alpha*Ve.y,Ve.z));
  const float lensq = Vh.x*Vh.x + Vh.y*Vh.y;
  const vec3f T1 = lensq > 0.f
    ? vec3f(-Vh.y,Vh.x,0.f) * (1.f / sqrt(lensq))
    : vec3f(1.f,0.f,0.f);
  const vec3f T2 = cross(Vh,T1);
  const float r = sqrt(u1);
  const float phi = TWO_PI * u2;
  const float t1 = r * cos(phi);
  float t2 = r * sin(phi);
  const float s = .5f * (1.f + Vh.z);
  t2 = (1.f - s) * sqrt(max(0.f,1.f - t1*t1)) + s * t2;
  const vec3f Nh = t1 * T1 + t2 * T2
    + sqrt(max(0.f,1.f - t1*t1 - t2*t2)) * Vh;
  return normalize(vec3f(alpha*Nh.x,alpha*Nh.y,max(0.f,Nh.z)));
}

float charlieD(float NdotH, float alpha)
{
  const float invAlpha = 1.f / max(alpha,1e-4f);
  const float sin2 = max(0.f,1.f - NdotH*NdotH);
  return (2.f + invAlpha) * pow(sin2,.5f*invAlpha) / (TWO_PI);
}

float charlieV(float NdotV, float NdotL)
{ return 1.f / (4.f * (NdotV + NdotL - NdotV*NdotL) + 1e-6f); }

vec3f fresnel0ToIor(vec3f F0)
{
  const vec3f s = sqrt(clamp(F0,vec3f(0.f),vec3f(.9999f)));
  return (1.f + s) / (1.f - s);
}

vec3f iorToFresnel0(vec3f transmittedIor, float incidentIor)
{
  const vec3f t = (transmittedIor - incidentIor) / (transmittedIor + incidentIor);
  return t * t;
}

float iorToFresnel0(float transmittedIor, float incidentIor)
{
  const float t = (transmittedIor - incidentIor) / (transmittedIor + incidentIor);
  return t * t;
}

vec3f evalSensitivity(float opd, vec3f shift)
{
  const float phase = TWO_PI * opd * 1e-9f;
  const vec3f val = vec3f(5.4856e-13f,4.4201e-13f,5.2481e-13f);
  const vec3f pos = vec3f(1.6810e+06f,1.7953e+06f,2.2084e+06f);
  const vec3f var_ = vec3f(4.3278e+09f,9.3046e+09f,6.6121e+09f);

  vec3f xyz = val * sqrt(TWO_PI * var_) * cos(pos * phase + shift)
    * exp(-var_ * phase * phase);
  xyz.x += 9.7470e-14f * sqrt(TWO_PI * 4.5282e+09f)
    * cos(2.2399e+06f * phase + shift.x)
    * exp(-4.5282e+09f * phase * phase);
  xyz /= 1.0685e-7f;

  return vec3f
    ( 3.2404542f * xyz.x - 1.5371385f * xyz.y - 0.4985314f * xyz.z,
     -0.9692660f * xyz.x + 1.8760108f * xyz.y + 0.0415560f * xyz.z,
      0.0556434f * xyz.x - 0.2040259f * xyz.y + 1.0572252f * xyz.z);
}

vec3f evalIridescence(float outsideIor,
                      float iridescenceIor,
                      float cosTheta1,
                      float thickness,
                      vec3f baseF0)
{
  const float iridescenceIorSafe = max(iridescenceIor,outsideIor + 1e-4f);
  const float sinTheta2Sq = pow2(outsideIor / iridescenceIorSafe)
    * (1.f - cosTheta1 * cosTheta1);
  const float cosTheta2Sq = 1.f - sinTheta2Sq;
  if (cosTheta2Sq < 0.f)
    return vec3f(1.f);
  const float cosTheta2 = sqrt(cosTheta2Sq);

  // first interface
  const float R0_12 = iorToFresnel0(iridescenceIorSafe,outsideIor);
  const float R12   = R0_12 + (1.f - R0_12) * pow5(1.f - cosTheta1);
  const float T121  = 1.f - R12;
  const float phi12 = iridescenceIorSafe < outsideIor ? ONE_PI : 0.f;
  const float phi21 = ONE_PI - phi12;

  // second interface
  const vec3f baseIor = fresnel0ToIor(clamp(baseF0,vec3f(0.f),vec3f(.9999f)));
  const vec3f R1      = iorToFresnel0(baseIor,iridescenceIorSafe);
  const vec3f R23     = R1 + (1.f - R1) * pow5(1.f - cosTheta2);
  const vec3f phi23
    = vec3f(baseIor.x < iridescenceIorSafe ? ONE_PI : 0.f,
            baseIor.y < iridescenceIorSafe ? ONE_PI : 0.f,
            baseIor.z < iridescenceIorSafe ? ONE_PI : 0.f);

  const float opd = 2.f * iridescenceIorSafe * thickness * cosTheta2;
  const vec3f phi = phi21 + phi23;

  const vec3f R123 = clamp(R12 * R23,vec3f(1e-5f),vec3f(.9999f));
  const vec3f r123 = sqrt(R123);
  const vec3f Rs   = pow2(T121) * R23 / (1.f - R123);

  vec3f I  = R12 + Rs;
  vec3f Cm = Rs - T121;
  for (int m=1;m<=2;++m) {
    Cm *= r123;
    const vec3f Sm = 2.f * evalSensitivity(float(m)*opd,float(m)*phi);
    I += Cm * Sm;
  }
  return max(I,vec3f(0.f));
}

vec3f mix(vec3f a, vec3f b, float t) { return a + (b-a)*t; }

/*! unpacked, full-precision parameters of the physically based BSDF */
struct PhysicallyBased {
  vec3f emissive;
  vec3f baseColor;
  vec3f normal;
  float metallic;
  float roughness;
  float transmission;
  float ior;
  float occlusion;
  float specular;
  vec3f specularColor;
  float clearcoat;
  float clearcoatRoughness;
  vec3f clearcoatNormal;
  float thickness;
  float attenuationDistance;
  vec3f attenuationColor;
  vec3f sheenColor;
  float sheenRoughness;
  float iridescence;
  float iridescenceIor;
  float iridescenceThickness;

  vec3f computeVolumeTransmission()
  {
    if (!(thickness > 0.f && attenuationDistance > 0.f
          && isFinite(attenuationDistance)))
      return vec3f(1.f);
    const float k = thickness / attenuationDistance;
    return vec3f(pow(max(attenuationColor.x,1e-6f),k),
                 pow(max(attenuationColor.y,1e-6f),k),
                 pow(max(attenuationColor.z,1e-6f),k));
  }

  vec3f computeTransmissionFilter()
  {
    const float t = max(0.f,(1.f - metallic) * transmission);
    return baseColor * t * computeVolumeTransmission();
  }

  vec3f computeDielectricF0(float eta)
  {
    const float iorF0 = pow2((1.f - eta) / (1.f + eta));
    return min(iorF0 * specularColor,vec3f(1.f)) * specular;
  }

  vec3f computeF0(float eta)
  { return mix(computeDielectricF0(eta),baseColor,metallic); }

  vec3f computeF90()
  { return mix(vec3f(ior == 1.f ? 0.f : specular),vec3f(1.f),metallic); }

  vec3f evalFresnelWithIridescence(vec3f F0, vec3f F90, float cosTheta)
  {
    vec3f F = F0 + (F90 - F0) * pow5(1.f - abs(cosTheta));
    if (iridescence > 0.f && iridescenceThickness > 0.f) {
      const vec3f iridescent
        = evalIridescence(1.f,iridescenceIor,cosTheta,iridescenceThickness,F0);
      F = mix(F,iridescent,iridescence);
    }
    return F;
  }

  EvalRes evaluate(float eta, vec3f N, vec3f Nc, vec3f V, vec3f L,
                   bool reflection, bool projected)
  {
    const float NdotV = dot(N,V);
    const float NdotL = dot(N,L);
    const bool baseSupported
      = NdotV > 0.f && (reflection ? (NdotL > 0.f) : (NdotL < 0.f));
    if (!reflection && (eta == 1.f || !baseSupported))
      return EvalRes.zero();

    vec3f Q = V + L;
    if (!reflection)
      Q = mad(vec3f(eta),V,L);
    const float length2 = dot(Q,Q);
    if (!(length2 > 0.f) || !isFinite(length2))
      return EvalRes.zero();
    vec3f H = Q / sqrt(length2);
    if (!reflection && dot(H,N) < 0.f) H = -H;
    const float VdotH = dot(V,H);
    const float LdotH = dot(L,H);
    if (!(VdotH > 0.f) || (!reflection && !(LdotH < 0.f)))
      return EvalRes.zero();

    const vec3f F0  = computeF0(eta);
    const vec3f F90 = computeF90();
    const vec3f Fv  = evalFresnelWithIridescence(F0,F90,NdotV);
    const vec3f transmissionFilter = computeTransmissionFilter();
    vec3f Fh = evalFresnelWithIridescence(F0,F90,VdotH);
    const vec3f Ltrans = refractVector(-V,H,eta);
    const bool tir
      = luminance(transmissionFilter) > 0.f && dot(Ltrans,Ltrans) == 0.f;
    if (tir) Fh = vec3f(1.f);
    const vec3f transmitEnergy
      = max(1.f - Fh,vec3f(0.f)) * transmissionFilter;
    const float reflW  = max(luminance(Fh),0.f);
    const float transW = max(luminance(transmitEnergy),0.f);
    const float reflectGivenSpec
      = (reflW + transW > 0.f) ? reflW / (reflW + transW) : 1.f;

    const float specSelW = max(luminance(Fv),0.f)
      + max(luminance(max(1.f - Fv,vec3f(0.f)) * transmissionFilter),0.f);
    // keep in sync with scatter()
    const float diffSelW
      = max(luminance(max(1.f - Fv,vec3f(0.f)) * baseColor
                      * (1.f - metallic)
                      * (1.f - transmission)
                      * occlusion),0.f)
      + max(luminance(sheenColor),0.f);
    const float baseSel = specSelW + diffSelW;

    EvalRes result = EvalRes.zero();
    if (baseSupported) {
      const float nv = max(NdotV,1e-6f);
      const float nl = max(abs(NdotL),1e-6f);
      const float NdotH  = max(dot(N,H),0.f);
      const float alpha  = max(pow2(roughness),1e-4f);
      const float alpha2 = alpha * alpha;
      const float D = ggxD(NdotH,alpha2);
      const float lambdaV = smithLambdaGGX(nv,alpha2);
      const float G1 = 1.f / (1.f + lambdaV);
      const float G2 = 1.f / (1.f + lambdaV + smithLambdaGGX(nl,alpha2));
      const float pSpec = baseSel > 0.f ? specSelW / baseSel : 0.f;
      const float pDiff = baseSel > 0.f ? diffSelW / baseSel : 0.f;

      if (reflection) {
        result.diffusePdf = pDiff * NdotL * ONE_OVER_PI;
        result.pdf = result.diffusePdf
          + pSpec * reflectGivenSpec * D * G1 / (4.f * nv);
        const vec3f Fdiff = evalFresnelWithIridescence(F0,F90,nv);
        const vec3f diffuseColor = mix(baseColor,vec3f(0.f),metallic);
        result.value = (1.f - Fdiff) * ONE_OVER_PI * diffuseColor
          * occlusion * (1.f - transmission)
          + Fh * D * G2 / (4.f * nv * nl);

        if (sheenColor.x > 0.f || sheenColor.y > 0.f || sheenColor.z > 0.f) {
          const float alphaS = max(pow2(sheenRoughness),1e-4f);
          const float sheenComp = 1.f - 0.157f * reduce_max(sheenColor);
          result.value = result.value * sheenComp
            + sheenColor * charlieD(NdotH,alphaS) * charlieV(nv,nl);
        }
        if (projected) result.value *= NdotL;
      } else {
        const float denom = eta * VdotH + LdotH;
        if (denom == 0.f) return EvalRes.zero();
        const float common = D * VdotH * abs(LdotH) / (denom * denom);
        result.pdf = pSpec * (1.f - reflectGivenSpec) * common * G1 / nv;
        result.value = transmitEnergy * (common * G2 * eta * eta / NdotV);
        if (!projected) result.value /= -NdotL;
      }
    }

    const float NcDotV = max(dot(Nc,V),0.f);
    const float NcDotL = dot(Nc,L);
    const float FcV = CLEARCOAT_F0 + (1.f - CLEARCOAT_F0) * pow5(1.f - NcDotV);
    const float ccProb = saturate(clearcoat * FcV);
    result.pdf        *= 1.f - ccProb;
    result.diffusePdf *= 1.f - ccProb;
    if (!reflection) {
      const float FcL
        = CLEARCOAT_F0 + (1.f - CLEARCOAT_F0) * pow5(1.f - abs(NcDotL));
      result.value *= (1.f - clearcoat * FcV) * (1.f - clearcoat * FcL);
    } else if (clearcoat > 0.f) {
      const float cv = max(NcDotV,1e-6f);
      const float FcVSafe
        = CLEARCOAT_F0 + (1.f - CLEARCOAT_F0) * pow5(1.f - cv);
      result.value *= 1.f - clearcoat * FcVSafe;
      if (NcDotV > 0.f && NcDotL > 0.f) {
        const float cl = max(NcDotL,1e-6f);
        const float NcDotH  = max(dot(Nc,H),0.f);
        const float alphaC  = max(pow2(clearcoatRoughness),1e-4f);
        const float alphaC2 = alphaC * alphaC;
        const float Dc = ggxD(NcDotH,alphaC2);
        const float lambdaC = smithLambdaGGX(cv,alphaC2);
        const float G1c = 1.f / (1.f + lambdaC);
        const float G2c = 1.f / (1.f + lambdaC + smithLambdaGGX(cl,alphaC2));
        const float FcH
          = CLEARCOAT_F0 + (1.f - CLEARCOAT_F0) * pow5(1.f - VdotH);
        result.value += vec3f(clearcoat * FcH * Dc * G2c / (4.f * cv * cl))
          * (projected ? NcDotL : 1.f);
        if (NcDotV > 1e-6f)
          result.pdf += ccProb * Dc * G1c / (4.f * cv);
      }
    }
    return result;
  }

  vec3f resolveNormal(ShadingInteraction interaction, vec3f n)
  {
    return adjustNormalForView(interaction.geometricNormal,
                               interaction.wo,
                               interaction.orientShadingNormal(n));
  }

  float getEta(ShadingInteraction interaction)
  { return interaction.insideMedium ? ior : (1.f / ior); }

  EvalRes evaluate(ShadingInteraction interaction, vec3f wi, bool projected)
  {
    const vec3f V  = interaction.wo;
    const vec3f N  = resolveNormal(interaction,normal);
    const vec3f Nc = resolveNormal(interaction,clearcoatNormal);
    const float side
      = dot(interaction.geometricNormal,wi)
      * dot(interaction.geometricNormal,V);
    if (side == 0.f) return EvalRes.zero();
    return evaluate(getEta(interaction),N,Nc,V,wi,side > 0.f,projected);
  }

  /*! if the given direction can be sampled, fill in everything that we
      have to know about it */
  void finishScatter(inout ScatterResult scatter,
                     ShadingInteraction interaction,
                     vec3f L, int type, bool transmission)
  {
    const float side
      = dot(interaction.geometricNormal,L)
      * dot(interaction.geometricNormal,interaction.wo);
    if (transmission ? (side >= 0.f) : (side <= 0.f)) return;
    const EvalRes e = evaluate(interaction,L,true);
    if (!(e.pdf > 0.f) || !isFinite(e.pdf)) return;
    scatter.dir        = L;
    scatter.pdf        = e.pdf;
    scatter.diffusePdf = e.diffusePdf;
    scatter.weight     = e.value/e.pdf;
    scatter.type       = type;
    scatter.event      = transmission ? EVENT_TRANSMISSION : EVENT_REFLECTION;
    scatter.eta        = transmission ? getEta(interaction) : 1.f;
  }

  /*! picks the direction to scatter into, if any. Returns true if
      finishScatter() still needs to be called for that direction */
  bool sampleDirection(inout ScatterResult scatter,
                       ShadingInteraction interaction,
                       inout Random random,
                       out vec3f L,
                       out int   type,
                       out bool  transmitted)
  {
    L           = vec3f(0.f);
    type        = SCATTER_GLOSSY;
    transmitted = false;

    const vec3f V   = interaction.wo;
    const vec3f N   = resolveNormal(interaction,normal);
    const vec3f Nc  = resolveNormal(interaction,clearcoatNormal);
    const float eta = getEta(interaction);

    const float NcDotV_world = max(dot(Nc,V),0.f);
    const float FcV_world
      = CLEARCOAT_F0 + (1.f - CLEARCOAT_F0) * pow5(1.f - NcDotV_world);
    const float clearcoatPick = saturate(clearcoat * FcV_world);

    bool pickClearcoat = false;
    if (clearcoatPick > 0.f)
      pickClearcoat = random.get() < clearcoatPick;
    if (pickClearcoat) {
      const linear3f toWorldC = frame(Nc);
      const vec3f VlocalC = xfmVectorTransposed(toWorldC,V);
      if (VlocalC.z <= 0.f) {
        scatter.type = SCATTER_NONE;
        return false;
      }
      const float alphaC = max(pow2(clearcoatRoughness),1e-4f);
      const float u1 = random.get();
      const float u2 = random.get();
      const vec3f HlocalC = sampleGGXVNDF(VlocalC,alphaC,u1,u2);
      const vec3f LlocalC = reflectVector(-VlocalC,HlocalC);
      if (LlocalC.z <= 0.f) {
        scatter.type = SCATTER_NONE;
        return false;
      }
      L = normalize(xfmVector(toWorldC,LlocalC));
      return true;
    }

    const linear3f toWorld = frame(N);
    const vec3f Vlocal = xfmVectorTransposed(toWorld,V);
    if (Vlocal.z <= 0.f) {
      scatter.type = SCATTER_NONE;
      return false;
    }
    const float NdotV = Vlocal.z;

    const vec3f F0  = computeF0(eta);
    const vec3f F90 = computeF90();
    const vec3f Fv  = evalFresnelWithIridescence(F0,F90,NdotV);
    const vec3f transmissionFilter = computeTransmissionFilter();
    const bool  hasTransmission = luminance(transmissionFilter) > 0.f;

    const float specSelW = max(luminance(Fv),0.f)
      + max(luminance(max(1.f - Fv,vec3f(0.f)) * transmissionFilter),0.f);
    const vec3f diffuseEnergy = max(1.f - Fv,vec3f(0.f))
      * baseColor * (1.f - metallic) * (1.f - transmission) * occlusion;
    // keep in sync with evaluate()
    const float sheenSelW = max(luminance(sheenColor),0.f);
    const float diffSelW = max(luminance(diffuseEnergy),0.f) + sheenSelW;
    const float baseSel = specSelW + diffSelW;
    if (baseSel <= 0.f) {
      scatter.type = SCATTER_NONE;
      return false;
    }
    const float pSpec = specSelW / baseSel;

    // diffuse lobe
    if (random.get() >= pSpec) {
      const float u1 = random.get();
      const float u2 = random.get();
      L = normalize(xfmVector(toWorld,cosineSampleHemisphere(vec2f(u1,u2))));
      type = SCATTER_DIFFUSE;
      return true;
    }

    // specular lobe
    const float alpha = max(pow2(roughness),1e-4f);
    const float u1 = random.get();
    const float u2 = random.get();
    const vec3f Hlocal = sampleGGXVNDF(Vlocal,alpha,u1,u2);
    const float VdotH  = max(dot(Vlocal,Hlocal),0.f);
    const vec3f Fh     = evalFresnelWithIridescence(F0,F90,VdotH);

    const vec3f Lrefl  = reflectVector(-Vlocal,Hlocal);
    const vec3f Ltrans = refractVector(-Vlocal,Hlocal,eta);
    const bool tir = hasTransmission && dot(Ltrans,Ltrans) == 0.f;
    const vec3f reflectEnergy  = tir ? vec3f(1.f) : Fh;
    const vec3f transmitEnergy
      = tir ? vec3f(0.f) : max(1.f - Fh,vec3f(0.f)) * transmissionFilter;
    const float reflW  = max(luminance(reflectEnergy),0.f);
    const float transW = max(luminance(transmitEnergy),0.f);
    const float specTotal = reflW + transW;
    const float reflectGivenSpec = specTotal > 0.f ? reflW / specTotal : 1.f;

    if (random.get() < reflectGivenSpec) {
      if (Lrefl.z <= 0.f) {
        scatter.type = SCATTER_NONE;
        return false;
      }
      L = normalize(xfmVector(toWorld,Lrefl));
      return true;
    }

    if (eta == 1.f) {
      // index matched, so this is a discrete straight ray
      const float cl = abs(dot(Nc,-V));
      const float exitAttenuation
        = 1.f - clearcoat
        * (CLEARCOAT_F0 + (1.f - CLEARCOAT_F0) * pow5(1.f - cl));
      scatter.dir    = -V;
      scatter.weight = transmitEnergy*exitAttenuation
        / (pSpec*(1.f-reflectGivenSpec));
      scatter.delta  = true;
      scatter.event  = EVENT_TRANSMISSION;
      scatter.type   = SCATTER_SPECULAR;
      return false;
    }
    L = normalize(xfmVector(toWorld,Ltrans));
    transmitted = true;
    return true;
  }

  void scatter(inout ScatterResult scatter,
               ShadingInteraction interaction,
               inout Random random)
  {
    // do this in two steps - rather than evaluating in each of the
    // branches - so evaluate() only gets inlined once
    vec3f L;
    int   type;
    bool  transmitted;
    if (sampleDirection(scatter,interaction,random,L,type,transmitted))
      finishScatter(scatter,interaction,L,type,transmitted);
  }
};

// ##################################################################
// packed BSDF
// ##################################################################

/*! what we store in the ray. MUST match PackedBSDF::Data in
    native/packedBSDF/PackedBSDF.h, which is a union of all BSDF types */
struct PackedBSDFData {
  uint words[19];
};

struct PackedBSDF {
  PackedBSDFData data;
  uint type;

  static PackedBSDF invalid()
  {
    PackedBSDF bsdf = {};
    bsdf.type = BSDF_INVALID;
    return bsdf;
  }

  [mutating] void setVec3f(int i, vec3f v)
  {
    data.words[i+0] = asuint(v.x);
    data.words[i+1] = asuint(v.y);
    data.words[i+2] = asuint(v.z);
  }
  vec3f getVec3f(int i)
  {
    return vec3f(asfloat(data.words[i+0]),
                 asfloat(data.words[i+1]),
                 asfloat(data.words[i+2]));
  }

  /*! same memory layout as native::packedBSDF::HGPhase */
  static PackedBSDF makeHGPhase(vec3f color, float scatteringAlbedo, float g,
                                vec3f emission)
  {
    PackedBSDF bsdf = {};
    bsdf.type = BSDF_HGPhase;
    bsdf.setVec3f(0,scatteringAlbedo * color);
    bsdf.data.words[3] = asuint(g);
    bsdf.setVec3f(4,emission);
    return bsdf;
  }
  
  static PackedBSDF makeSimplePhase(vec3f color)
  {
    PackedBSDF bsdf = {};
    bsdf.type = BSDF_SimplePhase;
    bsdf.setVec3f(0,.7f * color);
    return bsdf;
  }

  static PackedBSDF makeLambertian(vec3f albedo)
  {
    PackedBSDF bsdf = {};
    bsdf.type = BSDF_Lambertian;
    bsdf.setVec3f(0,albedo);
    return bsdf;
  }

  /*! same memory layout as native::packedBSDF::PhysicallyBased */
  static PackedBSDF makePhysicallyBased(PhysicallyBased p)
  {
    PackedBSDF bsdf = {};
    bsdf.type = BSDF_PhysicallyBased;
    bsdf.setVec3f(0,p.emissive);
    bsdf.data.words[ 3] = packHalf2(p.baseColor.x,p.baseColor.y);
    bsdf.data.words[ 4] = packHalf2(p.baseColor.z,p.normal.x);
    bsdf.data.words[ 5] = packHalf2(p.normal.y,p.normal.z);
    bsdf.data.words[ 6] = packHalf2(p.metallic,p.roughness);
    bsdf.data.words[ 7] = packHalf2(p.transmission,p.ior);
    bsdf.data.words[ 8] = packHalf2(p.occlusion,p.specular);
    bsdf.data.words[ 9] = packHalf2(p.specularColor.x,p.specularColor.y);
    bsdf.data.words[10] = packHalf2(p.specularColor.z,p.clearcoat);
    bsdf.data.words[11] = packHalf2(p.clearcoatRoughness,p.clearcoatNormal.x);
    bsdf.data.words[12] = packHalf2(p.clearcoatNormal.y,p.clearcoatNormal.z);
    bsdf.data.words[13] = packHalf2(p.thickness,p.attenuationDistance);
    bsdf.data.words[14] = packHalf2(p.attenuationColor.x,p.attenuationColor.y);
    bsdf.data.words[15] = packHalf2(p.attenuationColor.z,p.sheenColor.x);
    bsdf.data.words[16] = packHalf2(p.sheenColor.y,p.sheenColor.z);
    bsdf.data.words[17] = packHalf2(p.sheenRoughness,p.iridescence);
    bsdf.data.words[18] = packHalf2(p.iridescenceIor,p.iridescenceThickness);
    return bsdf;
  }

  PhysicallyBased getPhysicallyBased()
  {
    PhysicallyBased p;
    p.emissive             = getVec3f(0);
    p.baseColor            = vec3f(unpackHalfLo(data.words[3]),
                                   unpackHalfHi(data.words[3]),
                                   unpackHalfLo(data.words[4]));
    // Half packing changes length; GGX and its sampling frame require
    // unit normals, especially when the specular lobe is very narrow.
    p.normal               = normalize(vec3f(unpackHalfHi(data.words[4]),
                                             unpackHalfLo(data.words[5]),
                                             unpackHalfHi(data.words[5])));
    p.metallic             = unpackHalfLo(data.words[6]);
    p.roughness            = unpackHalfHi(data.words[6]);
    p.transmission         = unpackHalfLo(data.words[7]);
    p.ior                  = unpackHalfHi(data.words[7]);
    p.occlusion            = unpackHalfLo(data.words[8]);
    p.specular             = unpackHalfHi(data.words[8]);
    p.specularColor        = vec3f(unpackHalfLo(data.words[9]),
                                   unpackHalfHi(data.words[9]),
                                   unpackHalfLo(data.words[10]));
    p.clearcoat            = unpackHalfHi(data.words[10]);
    p.clearcoatRoughness   = unpackHalfLo(data.words[11]);
    p.clearcoatNormal      = normalize(vec3f(unpackHalfHi(data.words[11]),
                                             unpackHalfLo(data.words[12]),
                                             unpackHalfHi(data.words[12])));
    p.thickness            = unpackHalfLo(data.words[13]);
    p.attenuationDistance  = unpackHalfHi(data.words[13]);
    p.attenuationColor     = vec3f(unpackHalfLo(data.words[14]),
                                   unpackHalfHi(data.words[14]),
                                   unpackHalfLo(data.words[15]));
    p.sheenColor           = vec3f(unpackHalfHi(data.words[15]),
                                   unpackHalfLo(data.words[16]),
                                   unpackHalfHi(data.words[16]));
    p.sheenRoughness       = unpackHalfLo(data.words[17]);
    p.iridescence          = unpackHalfHi(data.words[17]);
    p.iridescenceIor       = unpackHalfLo(data.words[18]);
    p.iridescenceThickness = unpackHalfHi(data.words[18]);
    return p;
  }

  vec3f getEmission()
  {
    if (type == BSDF_PhysicallyBased) return getVec3f(0);
    if (type == BSDF_HGPhase)         return getVec3f(4);
    return vec3f(0.f);
  }

  // ------------------------------------------------------------------
  // lambertian
  // ------------------------------------------------------------------
  float lambertianPdf(ShadingInteraction interaction, vec3f N, vec3f wi)
  {
    if (dot(N,interaction.wo) <= 0.f
        || dot(interaction.geometricNormal,wi)
        *  dot(interaction.geometricNormal,interaction.wo) <= 0.f)
      return 0.f;
    return max(dot(N,wi),0.f) * ONE_OVER_PI;
  }

  EvalRes evalLambertian(ShadingInteraction interaction, vec3f wi)
  {
    const vec3f N = interaction.orientShadingNormal(interaction.shadingNormal);
    const float p = lambertianPdf(interaction,N,wi);
    if (!(p > 0.f)) return EvalRes.zero();
    EvalRes res = EvalRes.create(getVec3f(0) * ONE_OVER_PI,p);
    res.diffusePdf = p;
    res.value *= max(dot(N,wi),0.f);
    return res;
  }

  void scatterLambertian(inout ScatterResult s,
                         ShadingInteraction interaction,
                         inout Random random)
  {
    const vec3f N = interaction.orientShadingNormal(interaction.shadingNormal);
    if (dot(N,interaction.wo) <= 0.f)
      return;
    const float u1 = random.get();
    const float u2 = random.get();
    s.dir = xfmVector(frame(N),cosineSampleHemisphere(vec2f(u1,u2)));
    s.pdf = lambertianPdf(interaction,N,s.dir);
    if (!(s.pdf > 0.f))
      return;
    s.diffusePdf = s.pdf;
    s.weight     = getVec3f(0);
    s.type       = SCATTER_DIFFUSE;
    s.event      = EVENT_REFLECTION;
  }

  // ------------------------------------------------------------------
  // what the renderer uses
  // ------------------------------------------------------------------

  /*! evaluate BSDF for (unit, world-space) direction wi that points away
      from the hit. includes the cosine for surfaces, but not for phase
      functions */
  EvalRes evalProjected(ShadingInteraction interaction, vec3f wi)
  {
    switch (type) {
    case BSDF_SimplePhase:
      return EvalRes.create(ONE_OVER_FOUR_PI*getVec3f(0),ONE_OVER_FOUR_PI);
    case BSDF_HGPhase: {
      const vec3f wi_in = normalize(-interaction.wo);
      const float density
        = hgPhase(asfloat(data.words[3]),dot(wi_in,normalize(wi)));
      return EvalRes.create(density*getVec3f(0),density);
    }
    case BSDF_Lambertian:
      return evalLambertian(interaction,wi);
    case BSDF_PhysicallyBased:
      return getPhysicallyBased().evaluate(interaction,wi,true);
    default:
      return EvalRes.zero();
    }
  }

  ScatterResult scatter(ShadingInteraction interaction, inout Random random)
  {
    ScatterResult s = ScatterResult.create();
    switch (type) {
    case BSDF_HGPhase: {
      const float g = asfloat(data.words[3]);
      const vec3f wi_in = normalize(-interaction.wo);
      s.dir    = sampleHGPhase(wi_in,g,random);
      s.pdf    = hgPhase(g,dot(wi_in,s.dir));
      s.weight = getVec3f(0);
      s.event  = EVENT_VOLUME;
      s.type   = SCATTER_VOLUME;
    } break;
    case BSDF_SimplePhase: {
      const float r1 = random.get();
      const float r2 = random.get();
      const float r  = sqrt(r2*(1.f-r2));
      s.dir    = vec3f(2.f*cos(TWO_PI*r1)*r,2.f*sin(TWO_PI*r1)*r,1.f-2.f*r2);
      s.pdf    = ONE_OVER_FOUR_PI;
      s.weight = getVec3f(0);
      s.event  = EVENT_VOLUME;
      s.type   = SCATTER_VOLUME;
    } break;
    case BSDF_Lambertian:
      scatterLambertian(s,interaction,random);
      break;
    case BSDF_PhysicallyBased:
      getPhysicallyBased().scatter(s,interaction,random);
      break;
    }
    return s;
  }
};
