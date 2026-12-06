// Device tests of the cardinality gate kernels (src/mc/kernel/cardinality.h): every slot count of the fixed form,
// with every slot used and with unused slots (fewer inputs than slots), and the counter and wide forms, in both the
// GPU and the CPU (lanes) form, in both work-group orders, at every bitpack width, against a host count. The gates
// cover at least, at most, exactly and other ranges, no inputs, k = 0, k > n, low > high, both polarities, and the
// 256-or-more inputs and thresholds that an 8-bit count cannot hold. Each gate's inputs have a density near its
// bounds, so both outputs occur.
//
// A second set of gates has swept inputs, whose count takes every value from 0 to n, at input counts on both sides of
// every boundary between slot counts, plane counts and forms, up to 65,536 inputs (through repeated input slots); a
// block of gates without inputs has an empty input table (#277). On the host, the bit-sliced comparison and adders are
// checked at every plane count the kernels use, up to counts of 2^32 - 1.
//
// The inputs are in arena slots reserved before the gate block, each gate's at descending slots, so a kernel that does
// not look its inputs up in the block's input table reads the wrong slots. The gates' slots start as the complement of
// their expected bitpacks, so a bitpack the kernel does not write fails; the input slots, and a guard slot after the
// block, must be unchanged.

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "mc/event/gate.h"
#include "mc/event/node.h"
#include "mc/kernel/cardinality.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <ios>
#include <numeric>
#include <span>
#include <sycl/sycl.hpp>
#include <utility>
#include <vector>

// Widths of 128 and 256 bits are rejected at compile time; see
// bitpack_width_compile_fail.cc and the mc.compile_fail.* tests.

namespace {

namespace ev = fuzzybits::mc::event;
using fuzzybits::mc::kernel::cardinality_form;
using fuzzybits::mc::kernel::gate_order;

template <typename Bitpack> using types = ev::node_types<Bitpack, std::int32_t, std::uint32_t>;

struct gate_spec {
    std::uint32_t positive;
    std::uint32_t negated;
    std::uint32_t low;
    std::uint32_t high;       // >= positive + negated: no upper bound
    unsigned density;         // random inputs: counted inputs are true with probability density / 8
    std::uint32_t repeat = 1; // each input slot is this many inputs in a row (divides positive and negated)
};

// How check_form fills a gate's inputs: random bits with the gate's density, or swept counts, where trial t counts
// t mod (m + 1) of the gate's m distinct input slots as true, so its count takes every value from 0 to n.
enum class input_fill { random, swept };

const std::vector<gate_spec> kGates{
    // fixed: slot counts 1, 2, 3, 4, 6, 8, 12 and 16, every slot used and some unused (0 in 1, 5 in 6, 7 in 8,
    // 9 in 12, 13 and 14 in 16)
    {0, 0, 0, 0, 4},
    {0, 0, 1, 1, 4},
    {1, 0, 1, 1, 4},
    {0, 1, 1, 1, 4},
    {1, 1, 1, 1, 4},
    {2, 0, 2, 2, 4},
    {3, 0, 2, 3, 4},
    {2, 1, 2, 3, 4},
    {0, 3, 2, 3, 4},
    {3, 0, 0, 1, 4},
    {2, 2, 2, 2, 4},
    {4, 0, 0, 4, 4},
    {3, 1, 5, 9, 4},
    {3, 2, 3, 2, 4},
    {3, 2, 2, 3, 4},
    {4, 2, 2, 6, 4},
    {7, 0, 0, 3, 4},
    {5, 3, 4, 8, 4},
    {8, 0, 1, 8, 2},
    {7, 1, 8, 8, 7},
    {9, 0, 5, 9, 4},
    {5, 4, 0, 4, 4},
    {6, 6, 6, 6, 4},
    {13, 0, 7, 13, 4},
    {7, 7, 5, 9, 4},
    {16, 0, 8, 8, 4},
    // counter
    {9, 8, 9, 17, 4},
    {12, 20, 16, 16, 4},
    {40, 24, 1, 64, 1},
    {0, 64, 64, 64, 7},
    {100, 155, 120, 135, 4},
    // wide
    {256, 0, 128, 256, 4},
    {150, 150, 150, 300, 4},
    {200, 100, 262, 300, 7},
    {257, 0, 0, 255, 7},
    {300, 300, 290, 310, 4},
    {1000, 24, 512, 512, 4},
};

// Gates for swept inputs, at input counts on both sides of every boundary between slot counts, plane counts and forms:
// the fixed form's slot counts filled and not, the counter's least and greatest input count for each of 5 to 8 planes,
// and the wide form's at 256, 1023 and 1024 inputs (10 and 12 planes) and, through repeated slots, 4096 (16 planes) and
// 65,536 (32). Each input count n has nine ranges: [0, 0], [n, n], [0, n - 1], [1, n], exactly half the distinct
// slots, the empty [2, 1], [p - 1, p] for the power of two p at or below n (where a plane carries), [n + 1, n + 1],
// and an upper bound past n. Range i negates the last i/8 of the inputs, from none to all.
std::vector<gate_spec> swept_gates() {
    std::vector<gate_spec> gates;
    const auto add = [&gates](const std::uint32_t n, const std::uint32_t repeat) {
        const std::uint32_t distinct = n / repeat;
        const std::uint32_t half = repeat * (distinct / 2);
        const std::uint32_t power = std::bit_floor(n);
        const std::array<std::array<std::uint32_t, 2>, 9> ranges{{
            {0, 0},
            {n, n},
            {0, n - 1},
            {1, n},
            {half, half},
            {2, 1},
            {power - 1, power},
            {n + 1, n + 1},
            {half, n + 5},
        }};
        for (std::uint32_t i = 0; i < ranges.size(); ++i) {
            const std::uint32_t negated = repeat * (i * distinct / 8);
            gates.push_back({.positive = n - negated, .negated = negated, .low = ranges[i][0], .high = ranges[i][1], .density = 0, .repeat = repeat});
        }
    };
    for (const std::uint32_t n : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 12u, 13u, 16u, 17u, 31u, 32u, 63u, 64u, 127u, 128u, 255u, 256u, 1023u, 1024u}) {
        add(n, 1);
    }
    add(4096, 16);
    add(65536, 256);
    return gates;
}

std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

// A word whose bits are 1 with probability eighths / 8.
template <typename Bitpack> Bitpack random_word(const unsigned eighths, const std::uint64_t seed) {
    std::uint64_t x = 0;
    for (unsigned digit = 0; digit < 3; ++digit) {
        const std::uint64_t r = splitmix64(seed * 3 + digit);
        x = ((eighths >> digit) & 1u) != 0 ? (x | r) : (x & r);
    }
    return static_cast<Bitpack>(x);
}

// The gates of `gates` whose input count takes form form_ and slot count slots_, as one block, evaluated on the device
// in lanes form lanes_form_ and in `order`, against a host count.
template <typename Bitpack, cardinality_form form_, std::uint32_t slots_, bool lanes_form_>
void check_form(sycl::queue &queue, const std::span<const gate_spec> gates, const input_fill fill, const std::uint32_t bitpacks_per_node,
                const gate_order order) {
    using T = types<Bitpack>;
    constexpr std::size_t kBits = sizeof(Bitpack) * 8;
    const std::size_t words = bitpacks_per_node;
    INFO("slots=" << slots_ << " lanes_form=" << lanes_form_);

    // The gates, by position in `gates`, which is also their PDAG index.
    std::vector<std::size_t> picked;
    std::size_t total_inputs = 0;
    std::size_t total_slots = 0;
    for (std::size_t k = 0; k < gates.size(); ++k) {
        const std::uint32_t n = gates[k].positive + gates[k].negated;
        if (fuzzybits::mc::kernel::cardinality_form_for(n) == form_ && fuzzybits::mc::kernel::cardinality_slots_for(n) == slots_) {
            picked.push_back(k);
            total_inputs += n;
            total_slots += n / gates[k].repeat;
        }
    }
    REQUIRE(!picked.empty());

    // The arena holds the inputs, then the gates, then a guard slot that the kernel must not write. `image` is the
    // arena as the host writes it before the kernel.
    auto arena = ev::output_arena<T>::create(queue, total_slots + picked.size() + 1, words);
    std::vector<Bitpack> image(arena.view().size());
    const auto bitpacks_of = [&image, words](const std::uint32_t slot) { return std::span<Bitpack>(image).subspan(std::size_t{slot} * words, words); };

    // Input slot k is inputs.end() - 1 - k. Random: positive inputs are true with the gate's density and negated ones
    // with its complement, so every counted input is true with probability density / 8. Swept: distinct slot d of m
    // counts as true in trial t when d < t mod (m + 1).
    const auto inputs = arena.reserve(total_slots);
    std::vector<std::vector<std::uint32_t>> input_slots(picked.size()); // per gate: positive, then negated
    ev::cardinality_gate_block_builder<T> builder;
    builder.reserve(picked.size(), total_inputs);
    std::uint32_t k = 0;
    for (std::size_t s = 0; s < picked.size(); ++s) {
        const gate_spec &g = gates[picked[s]];
        const std::uint32_t distinct = (g.positive + g.negated) / g.repeat;
        // Swept counts take every value from 0 to n only with more trials than distinct slots.
        REQUIRE((fill == input_fill::random || words * kBits > distinct));
        for (std::uint32_t d = 0; d < distinct; ++d, ++k) {
            const auto slot = static_cast<std::uint32_t>(inputs.end() - 1 - k);
            const bool positive = d < g.positive / g.repeat;
            const auto bits = bitpacks_of(slot);
            for (std::size_t w = 0; w < words; ++w) {
                if (fill == input_fill::random) {
                    bits[w] = random_word<Bitpack>(positive ? g.density : 8 - g.density, k * words + w);
                } else {
                    Bitpack counted = 0;
                    for (std::size_t bit = 0; bit < kBits; ++bit) {
                        if (d < (w * kBits + bit) % (distinct + 1)) {
                            counted = static_cast<Bitpack>(counted | (Bitpack{1} << bit));
                        }
                    }
                    bits[w] = positive ? counted : static_cast<Bitpack>(~counted);
                }
            }
            input_slots[s].insert(input_slots[s].end(), g.repeat, slot);
        }
        const std::span<const std::uint32_t> slots(input_slots[s]);
        builder.add(static_cast<std::int32_t>(picked[s]), slots.first(g.positive), slots.subspan(g.positive), {.low = g.low, .high = g.high});
    }
    const auto block = builder.build(queue, arena);
    const auto guard = arena.reserve(1);
    REQUIRE(block.size() == picked.size());
    // The input table holds exactly the inputs: the fixed form reads slot j only when j < num_inputs, so a gate with
    // unused slots has no entries for them.
    CHECK(block.inputs().size() == total_inputs);
    {
        const auto bits = bitpacks_of(guard.first);
        for (std::size_t w = 0; w < words; ++w) {
            bits[w] = random_word<Bitpack>(4, k * words + w);
        }
    }

    // The host count. A gate's slot starts as the complement of its expected bitpacks, so a bitpack the kernel does
    // not write cannot match.
    std::vector<Bitpack> want(picked.size() * words);
    std::size_t ones = 0;
    for (std::uint32_t s = 0; s < block.size(); ++s) {
        const gate_spec &g = gates[picked[s]];
        // The inputs as runs of one slot and polarity, each counted as often as it repeats.
        struct run final {
            std::span<const Bitpack> bits;
            bool negated;
            std::uint32_t times;
        };
        std::vector<run> in;
        for (std::size_t i = 0; i < input_slots[s].size(); ++i) {
            const bool negated = i >= g.positive;
            if (i > 0 && input_slots[s][i] == input_slots[s][i - 1] && negated == in.back().negated) {
                ++in.back().times;
            } else {
                in.push_back({bitpacks_of(input_slots[s][i]), negated, 1});
            }
        }
        const auto out = bitpacks_of(block.slot(s));
        std::vector<Bitpack> counted(in.size());
        for (std::size_t w = 0; w < words; ++w) {
            // Input i as it counts: complemented when negated.
            for (std::size_t i = 0; i < in.size(); ++i) {
                counted[i] = in[i].negated ? static_cast<Bitpack>(~in[i].bits[w]) : in[i].bits[w];
            }
            Bitpack expected = 0;
            for (std::size_t bit = 0; bit < kBits; ++bit) {
                std::uint32_t count = 0;
                for (std::size_t i = 0; i < in.size(); ++i) {
                    count += ((counted[i] >> bit) & 1u) != 0 ? in[i].times : 0;
                }
                if (count >= g.low && count <= g.high) {
                    expected = static_cast<Bitpack>(expected | (Bitpack{1} << bit));
                }
            }
            want[s * words + w] = expected;
            out[w] = static_cast<Bitpack>(~expected);
            ones += static_cast<std::size_t>(std::popcount(expected));
        }
    }
    // Both outputs occur, so a kernel that wrote a constant would fail.
    CHECK(ones > 0);
    CHECK(ones < picked.size() * words * kBits);

    queue.memcpy(arena.view().data(), image.data(), image.size() * sizeof(Bitpack)).wait_and_throw();
    using kernel_t = fuzzybits::mc::kernel::cardinality<T, form_, slots_, lanes_form_>;
    const kernel_t kernel(block.view(), order);
    queue.submit([&](sycl::handler &cgh) { cgh.parallel_for(kernel.get_range(), kernel); });
    queue.wait_and_throw();

    std::vector<Bitpack> after(image.size());
    queue.memcpy(after.data(), arena.view().data(), after.size() * sizeof(Bitpack)).wait_and_throw();

    std::size_t mismatches = 0;
    for (std::uint32_t s = 0; s < block.size(); ++s) {
        const gate_spec &g = gates[picked[s]];
        for (std::size_t w = 0; w < words; ++w) {
            const Bitpack got = after[std::size_t{block.slot(s)} * words + w];
            const Bitpack expected = want[s * words + w];
            if (got != expected && ++mismatches <= 8) {
                UNSCOPED_INFO("gate " << picked[s] << " n=" << g.positive + g.negated << " negated=" << g.negated << " [" << g.low << ", " << g.high
                                      << "] bitpack=" << w << std::hex << " got=0x" << static_cast<std::uint64_t>(got) << " want=0x"
                                      << static_cast<std::uint64_t>(expected));
            }
        }
    }
    CHECK(mismatches == 0);

    // The kernel writes only its gates' slots: the inputs, and the guard slot after the block, are as the host wrote
    // them.
    const auto run = [words](const std::vector<Bitpack> &copy, const ev::slot_range<std::uint32_t> range) {
        return std::span<const Bitpack>(copy).subspan(std::size_t{range.first} * words, std::size_t{range.count} * words);
    };
    CHECK(std::ranges::equal(run(after, inputs), run(image, inputs)));
    CHECK(std::ranges::equal(run(after, guard), run(image, guard)));
}

// The bit-sliced arithmetic on the host, with 64 trials to a word: bit j of plane p is bit p of trial j's count.
namespace cd = fuzzybits::mc::kernel::cardinality_detail;

// Up to 64 counts as Q planes.
template <int Q> void to_planes(std::uint64_t (&c)[Q], const std::span<const std::uint64_t> counts) {
    for (int p = 0; p < Q; ++p) {
        c[p] = 0;
        for (std::size_t j = 0; j < counts.size(); ++j) {
            c[p] |= ((counts[j] >> p) & 1u) << j;
        }
    }
}

// Trial j's count in Q planes.
template <int Q> std::uint64_t count_at(const std::uint64_t (&c)[Q], const std::size_t j) {
    std::uint64_t count = 0;
    for (int p = 0; p < Q; ++p) {
        count |= ((c[p] >> j) & 1u) << p;
    }
    return count;
}

// Counts that Q planes hold: all of them up to 12 planes; above that, 0 and those within 1 of a power of two, where
// a plane carries, up to 2^Q - 1.
template <int Q> std::vector<std::uint64_t> counts_for() {
    constexpr std::uint64_t kEnd = std::uint64_t{1} << Q;
    std::vector<std::uint64_t> counts;
    if constexpr (Q <= 12) {
        counts.resize(kEnd);
        std::iota(counts.begin(), counts.end(), std::uint64_t{0});
    } else {
        counts.push_back(0);
        for (int p = 1; p < Q; ++p) {
            const std::uint64_t power = std::uint64_t{1} << p;
            counts.insert(counts.end(), {power - 1, power, power + 1});
        }
        counts.push_back(kEnd - 1);
        std::ranges::sort(counts);
        const auto [first, last] = std::ranges::unique(counts);
        counts.erase(first, last);
    }
    return counts;
}

// at_least<Q> against count >= k at every count of counts_for<Q>, for each of them as k and for 2^Q, 2^Q + 1 and
// 2^64 - 1, which take the branch for thresholds no count reaches.
template <int Q> void check_at_least() {
    const auto counts = counts_for<Q>();
    auto thresholds = counts;
    thresholds.insert(thresholds.end(), {std::uint64_t{1} << Q, (std::uint64_t{1} << Q) + 1, ~std::uint64_t{0}});
    std::size_t mismatches = 0;
    for (std::size_t first = 0; first < counts.size(); first += 64) {
        const auto trials = std::span(counts).subspan(first, std::min<std::size_t>(64, counts.size() - first));
        std::uint64_t c[Q];
        to_planes(c, trials);
        for (const std::uint64_t k : thresholds) {
            std::uint64_t got = 0;
            cd::at_least<Q>(got, c, k);
            for (std::size_t j = 0; j < trials.size(); ++j) {
                if ((((got >> j) & 1u) != 0) != (trials[j] >= k) && ++mismatches <= 8) {
                    UNSCOPED_INFO("planes=" << Q << " count=" << trials[j] << " k=" << k);
                }
            }
        }
    }
    CHECK(mismatches == 0);
}

// add8<Q>, and add_at<0> and add_at<3> (one input, and a block's eights), against integer addition, from counts just
// below each power of two, where the sum carries into the next plane, and from random counts; every count leaves room
// for 8 more below 2^Q.
template <int Q> void check_adders() {
    constexpr std::uint64_t kRoom = (std::uint64_t{1} << Q) - 9;
    std::vector<std::uint64_t> counts;
    for (int p = 1; p < Q; ++p) {
        const std::uint64_t power = std::uint64_t{1} << p;
        for (std::uint64_t below = 1; below <= std::min<std::uint64_t>(8, power); ++below) {
            counts.push_back(power - below);
        }
    }
    for (std::uint64_t i = 0; i < 128; ++i) {
        counts.push_back(splitmix64(i) % (kRoom + 1));
    }
    std::erase_if(counts, [](const std::uint64_t count) { return count > kRoom; });

    std::size_t mismatches = 0;
    const auto expect = [&mismatches](const char *what, const std::uint64_t from, const std::uint64_t got, const std::uint64_t want) {
        if (got != want && ++mismatches <= 8) {
            UNSCOPED_INFO(what << " planes=" << Q << " from=" << from << " got=" << got << " want=" << want);
        }
    };
    for (std::size_t first = 0; first < counts.size(); first += 64) {
        const auto trials = std::span<const std::uint64_t>(counts).subspan(first, std::min<std::size_t>(64, counts.size() - first));
        // Eight inputs: all true, all false, then random.
        for (std::uint64_t round = 0; round < 16; ++round) {
            std::uint64_t x[8];
            for (std::uint64_t i = 0; i < 8; ++i) {
                x[i] = round == 0 ? ~std::uint64_t{0} : round == 1 ? 0 : splitmix64((first * 16 + round) * 8 + i);
            }
            std::uint64_t c[Q];
            to_planes(c, trials);
            cd::add8<Q>(c, x);
            for (std::size_t j = 0; j < trials.size(); ++j) {
                std::uint64_t ones = 0;
                for (const std::uint64_t input : x) {
                    ones += (input >> j) & 1u;
                }
                expect("add8", trials[j], count_at(c, j), trials[j] + ones);
            }
            to_planes(c, trials);
            cd::add_at<0>(c, x[0]);
            for (std::size_t j = 0; j < trials.size(); ++j) {
                expect("add_at<0>", trials[j], count_at(c, j), trials[j] + ((x[0] >> j) & 1u));
            }
            to_planes(c, trials);
            cd::add_at<3>(c, x[0]);
            for (std::size_t j = 0; j < trials.size(); ++j) {
                expect("add_at<3>", trials[j], count_at(c, j), trials[j] + 8 * ((x[0] >> j) & 1u));
            }
        }
    }
    CHECK(mismatches == 0);
}

} // namespace

TEMPLATE_TEST_CASE("cardinality kernels match a host count in every form", "[mc][cardinality]", std::uint8_t, std::uint16_t, std::uint32_t, std::uint64_t) {
    using Bitpack = TestType;
    // Bitpacks per node per pass. In the lanes form (kGateCpuLanes = 8 bitpacks per work-item) 4 is a tail alone, 32
    // whole vectors and 37 whole vectors and a tail; in the GPU form (256 work-items per work-group) 296 takes two
    // work-groups per gate, and in the lanes form (64 work-items of 8 bitpacks) 592 does, so the two orders map
    // work-groups to gates differently in both forms.
    const std::uint32_t bitpacks_per_node = GENERATE(4u, 32u, 37u, 296u, 592u);
    const auto order = GENERATE(gate_order::gate_major, gate_order::block_major);

    sycl::queue queue;
    INFO("device=" << queue.get_device().get_info<sycl::info::device::name>() << " bits=" << sizeof(Bitpack) * 8 << " bitpacks_per_node=" << bitpacks_per_node
                   << " block_major=" << (order == gate_order::block_major));

    SECTION("fixed") {
        // Every slot count; a gate takes the smallest that holds its inputs (cardinality_slots_for).
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            (check_form<Bitpack, cardinality_form::fixed, fuzzybits::mc::kernel::kCardinalitySlots[I], false>(queue, kGates, input_fill::random,
                                                                                                              bitpacks_per_node, order),
             ...);
            (check_form<Bitpack, cardinality_form::fixed, fuzzybits::mc::kernel::kCardinalitySlots[I], true>(queue, kGates, input_fill::random,
                                                                                                             bitpacks_per_node, order),
             ...);
        }(std::make_index_sequence<fuzzybits::mc::kernel::kCardinalitySlots.size()>{});
    }
    SECTION("counter") {
        check_form<Bitpack, cardinality_form::counter, 0, false>(queue, kGates, input_fill::random, bitpacks_per_node, order);
        check_form<Bitpack, cardinality_form::counter, 0, true>(queue, kGates, input_fill::random, bitpacks_per_node, order);
    }
    SECTION("wide") {
        check_form<Bitpack, cardinality_form::wide, 0, false>(queue, kGates, input_fill::random, bitpacks_per_node, order);
        check_form<Bitpack, cardinality_form::wide, 0, true>(queue, kGates, input_fill::random, bitpacks_per_node, order);
    }
}

TEST_CASE("cardinality forms and slot counts by input count", "[mc][cardinality]") {
    using fuzzybits::mc::kernel::cardinality_form_for;
    using fuzzybits::mc::kernel::cardinality_slots_for;
    CHECK(cardinality_form_for(0) == cardinality_form::fixed);
    CHECK(cardinality_form_for(16) == cardinality_form::fixed);
    CHECK(cardinality_form_for(17) == cardinality_form::counter);
    CHECK(cardinality_form_for(255) == cardinality_form::counter);
    CHECK(cardinality_form_for(256) == cardinality_form::wide);
    CHECK(cardinality_slots_for(0) == 1);
    CHECK(cardinality_slots_for(3) == 3);
    CHECK(cardinality_slots_for(5) == 6);
    CHECK(cardinality_slots_for(7) == 8);
    CHECK(cardinality_slots_for(9) == 12);
    CHECK(cardinality_slots_for(13) == 16);
    CHECK(cardinality_slots_for(17) == 0);
}

TEMPLATE_TEST_CASE("cardinality kernels match a host count at every count from 0 to n", "[mc][cardinality]", std::uint8_t, std::uint64_t) {
    using Bitpack = TestType;
    // Enough trials for every count of the gates with the most distinct slots (1024) to occur; in the lanes form the
    // last bitpack is a partial vector. One work-group holds all of a gate's bitpacks in either form, so the two orders
    // map work-groups to gates alike; the test above runs both.
    constexpr std::uint32_t kBits = sizeof(Bitpack) * 8;
    const std::uint32_t bitpacks_per_node = (1025 + kBits - 1) / kBits;
    const auto gates = swept_gates();
    const auto order = gate_order::gate_major;

    sycl::queue queue;
    INFO("device=" << queue.get_device().get_info<sycl::info::device::name>() << " bits=" << kBits << " bitpacks_per_node=" << bitpacks_per_node);

    SECTION("fixed") {
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            (check_form<Bitpack, cardinality_form::fixed, fuzzybits::mc::kernel::kCardinalitySlots[I], false>(queue, gates, input_fill::swept,
                                                                                                              bitpacks_per_node, order),
             ...);
            (check_form<Bitpack, cardinality_form::fixed, fuzzybits::mc::kernel::kCardinalitySlots[I], true>(queue, gates, input_fill::swept, bitpacks_per_node,
                                                                                                             order),
             ...);
        }(std::make_index_sequence<fuzzybits::mc::kernel::kCardinalitySlots.size()>{});
    }
    SECTION("counter") {
        check_form<Bitpack, cardinality_form::counter, 0, false>(queue, gates, input_fill::swept, bitpacks_per_node, order);
        check_form<Bitpack, cardinality_form::counter, 0, true>(queue, gates, input_fill::swept, bitpacks_per_node, order);
    }
    SECTION("wide") {
        check_form<Bitpack, cardinality_form::wide, 0, false>(queue, gates, input_fill::swept, bitpacks_per_node, order);
        check_form<Bitpack, cardinality_form::wide, 0, true>(queue, gates, input_fill::swept, bitpacks_per_node, order);
    }
}

TEST_CASE("cardinality kernels evaluate a block whose input table is empty", "[mc][cardinality]") {
    // A block of gates without inputs: its input table allocates nothing (#277), so the kernel must not read it, and
    // each gate compares the count 0 with its range.
    const std::vector<gate_spec> none{{0, 0, 0, 0, 4}, {0, 0, 1, 1, 4}, {0, 0, 0, 7, 4}, {0, 0, 2, 1, 4}};
    sycl::queue queue;
    INFO("device=" << queue.get_device().get_info<sycl::info::device::name>());
    check_form<std::uint64_t, cardinality_form::fixed, 1, false>(queue, none, input_fill::random, 37, gate_order::gate_major);
    check_form<std::uint64_t, cardinality_form::fixed, 1, true>(queue, none, input_fill::random, 37, gate_order::gate_major);
}

TEST_CASE("bit-sliced counting is exact at every plane count the kernels use", "[mc][cardinality]") {
    // The fixed form counts in 1 to 5 planes, the counter in 4 to 8 and the wide form in 10, 12, 16 and 32. The kernel
    // tests reach counts up to 65,536; these reach every plane.
    SECTION("at_least") {
        check_at_least<1>();
        check_at_least<2>();
        check_at_least<3>();
        check_at_least<4>();
        check_at_least<5>();
        check_at_least<6>();
        check_at_least<7>();
        check_at_least<8>();
        check_at_least<10>();
        check_at_least<12>();
        check_at_least<16>();
        check_at_least<32>();
    }
    SECTION("in_range, with and without an upper bound") {
        // Every n that 4 planes hold, every range up to [n + 2, n + 2] and every count up to n: high >= n is no upper
        // bound.
        constexpr int Q = 4;
        std::size_t mismatches = 0;
        for (std::uint64_t n = 0; n < 16; ++n) {
            std::vector<std::uint64_t> counts(n + 1);
            std::iota(counts.begin(), counts.end(), std::uint64_t{0});
            std::uint64_t c[Q];
            to_planes(c, counts);
            for (std::uint64_t low = 0; low <= n + 2; ++low) {
                for (std::uint64_t high = 0; high <= n + 2; ++high) {
                    std::uint64_t got = 0;
                    cd::in_range<Q>(got, c, low, high, n);
                    for (const std::uint64_t count : counts) {
                        if ((((got >> count) & 1u) != 0) != (low <= count && count <= high) && ++mismatches <= 8) {
                            UNSCOPED_INFO("n=" << n << " [" << low << ", " << high << "] count=" << count);
                        }
                    }
                }
            }
        }
        CHECK(mismatches == 0);
    }
    SECTION("add8 and add_at") {
        check_adders<4>();
        check_adders<5>();
        check_adders<6>();
        check_adders<7>();
        check_adders<8>();
        check_adders<10>();
        check_adders<12>();
        check_adders<16>();
        check_adders<32>();
    }
}
