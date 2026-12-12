// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#pragma once

/*! \file native/slang/bounce.slang.h Slang equivalent of
    native/render/Bounce.h, see there for explanations */

#include "native/slang/world.slang.h"

/*! both MUST match native/render/Bounce.h */
static const int MAX_PATH_DEPTH      = 10;
static const int MAX_DIFFUSE_BOUNCES = 1;

float safe_eps(float f, vec3f v)
{ return max(f,1e-6f*reduce_max(abs(v))); }

float continuationPdf(float pdf, float diffusePdf, bool isDiffuseBudgetSpent)
{ return isDiffuseBudgetSpent ? max(pdf-diffusePdf,0.f) : pdf; }

bool hasEnvironment(World w, Renderer r)
{ return w.envMapLight.isValid() || r.ambientRadiance > 0.f; }

int lightCount(World w, Renderer r)
{
  return w.numQuadLights + w.numDirLights + w.numPointLights
    + w.numSpotLights
    + (hasEnvironment(w,r) ? 1 : 0);
}

float environmentProbability(World w, Renderer r, vec3f dir)
{
  if (!hasEnvironment(w,r))
    return 0.f;
  return (w.envMapLight.isValid()
          ? w.envMapLight.pdf(dir)
          : ONE_OVER_FOUR_PI)
    / float(lightCount(w,r));
}

bool sampleLights(out LightSample s, World w, Renderer r, vec3f P,
                  inout Random random)
{
  s = {};
  const int count = lightCount(w,r);
  if (count == 0)
    return false;
  int index = min(int(random.get() * count),count-1);
  s.selectionProbability = 1.f / float(count);

  if (index < w.numQuadLights) {
    const QuadLight light = w.quadLights[index];
    const float u = random.get();
    const float v = random.get();
    const vec3f delta = light.corner + u * light.edge0 + v * light.edge1 - P;
    const float d2 = dot(delta,delta);
    if (!(d2 > 0.f) || !(light.area > 0.f))
      return false;
    s.distance  = sqrt(d2);
    s.direction = delta / s.distance;
    const float cosine = -dot(light.normal,s.direction);
    if (!(cosine > 0.f))
      return false;
    s.radiance = light.emission;
    s.pdf      = d2 / (light.area * cosine);
    return s.pdf > 0.f && isFinite(s.pdf);
  }
  index -= w.numQuadLights;

  if (index < w.numDirLights) {
    const DirLight light = w.dirLights[index];
    s.direction = -light.direction;
    s.distance  = BARNEY_INF;
    s.radiance  = light.color * light.radiance;
    s.delta     = true;
    return true;
  }
  index -= w.numDirLights;

  if (index < w.numPointLights) {
    const PointLight light = w.pointLights[index];
    const vec3f delta = light.position - P;
    const float d2 = dot(delta,delta);
    if (!(d2 > 0.f))
      return false;
    s.distance  = sqrt(d2);
    s.direction = delta / s.distance;
    s.radiance  = light.radianceTowards(P) / d2;
    s.delta     = true;
    return true;
  }
  index -= w.numPointLights;

  if (index < w.numSpotLights) {
    const SpotLight light = w.spotLights[index];
    vec3f lightP = light.position;
    if (light.area > 0.f) {
      // uniform sample on the (transformed) ring
      const float rho
        = sqrt(light.innerFrac2 + random.get() * (1.f - light.innerFrac2));
      const float phi = TWO_PI * random.get();
      lightP = lightP
        + (rho * cos(phi)) * light.du
        + (rho * sin(phi)) * light.dv;
    }
    const vec3f delta = lightP - P;
    const float d2 = dot(delta,delta);
    if (!(d2 > 0.f))
      return false;
    s.distance  = sqrt(d2);
    s.direction = delta / s.distance;
    const float cosine = -dot(light.axis,s.direction);
    const float coneWeight = light.coneWeight(cosine);
    float profile = coneWeight;
    if (light.lambertian != 0)
      profile *= max(cosine,0.f);
    if (!(profile > 0.f))
      return false;
    if (light.area > 0.f) {
      s.radiance = light.color * (light.emission * coneWeight);
      s.pdf      = d2 / (light.area * cosine);
      return s.pdf > 0.f && isFinite(s.pdf);
    }
    s.radiance = light.color * (light.emission * profile / d2);
    s.delta    = true;
    return true;
  }

  if (w.envMapLight.isValid()) {
    s = w.envMapLight.sample(random);
    s.selectionProbability = 1.f / float(count);
  } else {
    s.direction = randomDirection(random);
    s.distance  = BARNEY_INF;
    s.radiance  = vec3f(r.ambientRadiance);
    s.pdf       = ONE_OVER_FOUR_PI;
  }
  s.environment = true;
  return s.pdf > 0.f && isFinite(s.pdf);
}

vec3f radianceFromEnv(World w, Renderer r, vec3f dir)
{
  if (!w.envMapLight.isValid())
    return vec3f(r.ambientRadiance);
  const vec3f d = normalize(xfmVector(w.envMapLight.toLocal,normalize(dir)));
  return w.envMapLight.scale
    * tex2D(w.envMapLight.texture,
            sphericalPhi(d) * ONE_OVER_TWO_PI,
            sphericalTheta(d) * ONE_OVER_PI).xyz;
}

void bounce(World world,
            Renderer renderer,
            inout vec3f fragment,
            inout Ray ray,
            inout PathState state,
            inout Ray shadowRay,
            inout PathState shadowState,
            int generation)
{
  const bool missed = !ray.hadHit();
  if (ray.isShadowRay()) {
    if (missed)
      fragment = state.throughput * state.misWeight;
    ray.markAsInvalid();
    return;
  }
  if (missed) {
    // Only primary rays ever see the background, and an explicitly
    // specified one takes precedence over the env map.
    if (generation == 0)
      fragment
        = (world.envMapLight.isValid() && world.envMapLight.visible != 0
           && renderer.bgSpecified == 0)
        ? radianceFromEnv(world,renderer,ray.dir)
        : state.missColor;
    else
      fragment
        = state.throughput * radianceFromEnv(world,renderer,ray.dir)
        * state.misWeight;
    ray.markAsInvalid();
    return;
  }

  const vec3f geometricNormal = ray.getGeometricNormal();
  const bool  volume = all_zero(geometricNormal);
  const vec3f V      = -normalize(ray.dir);
  const vec3f orientedGeometricNormal
    = (dot(geometricNormal,V) > 0.f) ? geometricNormal : -geometricNormal;
  const PackedBSDF bsdf = ray.getBSDF();
  const vec3f incoming  = state.throughput;
  fragment += incoming * bsdf.getEmission();
  ShadingInteraction interaction;
  interaction.P               = ray.P;
  interaction.geometricNormal = orientedGeometricNormal;
  interaction.shadingNormal   = ray.getShadingNormal();
  interaction.wo              = V;
  interaction.insideMedium    = ray.isInMedium();
  const float epsilon = safe_eps(1e-4f,interaction.P);
  Random random = Random.create(ray.rngSeed,asuint(ray.tMax));
  bool canContinue = generation < MAX_PATH_DEPTH;
  const bool isDiffuseBudgetSpent
    = state.numDiffuseBounces >= MAX_DIFFUSE_BOUNCES;
  const bool isPhaseFunction
    = bsdf.type == BSDF_HGPhase || bsdf.type == BSDF_SimplePhase;
  if (isPhaseFunction)
    // MUST match the BARNEY_USE_MULTI_SCATTERING version of Bounce.h
    canContinue = canContinue && renderer.volumeMultiScatter != 0
      && state.numVolumeBounces < renderer.maxVolumeBounces;

  LightSample light;
  if (sampleLights(light,world,renderer,interaction.P,random)) {
    const EvalRes e = bsdf.evalProjected(interaction,light.direction);
    const float probability
      = light.selectionProbability * (light.delta ? 1.f : light.pdf);
    if (probability > 0.f && reduce_max(e.value) > 0.f) {
      const vec3f offset
        = volume
        ? V
        : (dot(orientedGeometricNormal,light.direction) > 0.f
           ? orientedGeometricNormal
           : -orientedGeometricNormal);
      const float competingPdf
        = (light.environment && canContinue)
        ? continuationPdf(e.pdf,e.diffusePdf,isDiffuseBudgetSpent)
        : 0.f;
      // makeShadowRay()
      shadowRay.setBSDFType(BSDF_INVALID);
      shadowRay.setFlag(RAY_IS_SHADOW_RAY,true);
      shadowRay.setFlag(RAY_DBG,      ray.getFlag(RAY_DBG));
      shadowRay.setFlag(RAY_CROSSHAIR,ray.getFlag(RAY_CROSSHAIR));
      shadowRay.org     = interaction.P + epsilon * offset;
      shadowRay.dir     = light.direction;
      shadowRay.tMax    = light.distance * (1.f - 2.f * epsilon);
      shadowRay.rngSeed = ray.rngSeed;
      ray.rngSeed.next(asuint(ray.tMax));
      shadowState.throughput
        = incoming * (e.value / (probability + competingPdf)) * light.radiance;
      shadowState.misWeight = 1.f;
      shadowState.pixelID   = state.pixelID;
    }
  }

  ray.markAsInvalid();
  if (!canContinue)
    return;
  const ScatterResult s = bsdf.scatter(interaction,random);
  if (!s.valid())
    return;
  const bool transmission = (s.event == EVENT_TRANSMISSION);
  if (!volume) {
    const float side = dot(orientedGeometricNormal,s.dir);
    if (transmission ? (side >= 0.f) : (side <= 0.f))
      return;
  }
  if (s.event == EVENT_VOLUME)
    state.numVolumeBounces = state.numVolumeBounces + 1;
  if (s.type == SCATTER_DIFFUSE) {
    if (isDiffuseBudgetSpent)
      return;
    state.numDiffuseBounces = state.numDiffuseBounces + 1;
  }
  ray.clearHit(BARNEY_INF);
  ray.dir = normalize(s.dir);
  ray.org = interaction.P
    + epsilon * (volume
                 ? ray.dir
                 : (transmission
                    ? -orientedGeometricNormal
                    : orientedGeometricNormal));
  if (transmission)
    ray.setFlag(RAY_IN_MEDIUM,!ray.isInMedium());
  state.throughput = incoming * s.weight;
  const float lightPdf = environmentProbability(world,renderer,ray.dir);
  state.misWeight
    = (s.delta || lightPdf == 0.f)
    ? 1.f
    : s.pdf / (continuationPdf(s.pdf,s.diffusePdf,isDiffuseBudgetSpent)
               + lightPdf);
}
