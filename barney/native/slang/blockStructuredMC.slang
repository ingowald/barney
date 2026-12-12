// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA
// CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*! \file native/slang/blockStructuredMC.slang Slang version of
    native/amr/BlockStructuredMC.dev.cu */

#include "native/slang/mcAccel.slang.h"
#include "native/slang/blockStructured.slang.h"

EXPORT_MC_VOLUME(BlockStructuredMC,BlockStructuredSampler)
EXPORT_MC_ISOSURFACE(BlockStructuredMC_Iso,BlockStructuredSampler)
