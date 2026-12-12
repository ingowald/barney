// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*! \file native/slang/umeshMC.slang Slang version of
    native/umesh/mc/UMeshMC.dev.cu */

#include "native/slang/mcAccel.slang.h"
#include "native/slang/umesh.slang.h"

EXPORT_MC_VOLUME(UMeshMC,UMeshSampler)
EXPORT_MC_ISOSURFACE(UMeshMC_Iso,UMeshSampler)
