#pragma once

#include "core/ir/graph.h"

namespace fujin {

Graph build_unet2d(int64_t in_channels = 3, int64_t out_channels = 2, int64_t base_channels = 64, int64_t height = 256, int64_t width = 256);

} // namespace fujin
