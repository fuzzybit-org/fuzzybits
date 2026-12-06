#pragma once

#include <ostream>

namespace fuzzybits::mc::event {
/**
 * @struct sample_shape
 * @brief The bitpacks a pass samples per node: batch_size × bitpacks_per_batch
 *
 * @details batch_size is 1; bitpacks_per_batch is B, the bitpacks per node per pass, which the sample shaper chooses
 * (executor/sample_shaper.h).
 *
 * @tparam size_t_ Integer type for size and indexing
 */
template <typename size_t_> struct sample_shape {
    /// @brief Batches per pass: 1
    size_t_ batch_size;

    /// @brief Bitpacks per node per batch: B
    size_t_ bitpacks_per_batch;

    /**
     * @brief Bitpacks per node per pass
     *
     * @return batch_size × bitpacks_per_batch: the size of a node's slot in the output arena (event/node.h)
     */
    size_t_ num_bitpacks() const { return batch_size * bitpacks_per_batch; }
};

template <typename size_t_> inline std::ostream &operator<<(std::ostream &os, const event::sample_shape<size_t_> &ss) {
    os << "batch_size= " << ss.batch_size << " | "
       << "bitpacks_per_batch= " << ss.bitpacks_per_batch << " | "
       << "num_bitpacks= " << ss.num_bitpacks();
    return os;
}
} // namespace fuzzybits::mc::event