#include "types.h"

namespace fujin {

int64_t shape_size(const Shape& shape) {
    int64_t s = 1;
    for (auto d : shape) {
        s *= d;
    }
    return s;
}

} // namespace fujin
