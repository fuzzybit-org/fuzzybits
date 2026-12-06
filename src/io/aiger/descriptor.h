#pragma once

// AIGER reader and writer for ir::pc. Reads combinational AIGER, ASCII `aag` and binary `aig`: no latches and no
// AIGER 1.9 sections (the B, C, J and F header counts must be 0). Symbol lines `i`, `l` and `o` are accepted; only
// input symbols are kept, as the inputs' parameter names (`i<pos>` when unnamed). Writes binary `aig` from a circuit
// already in AIG form (two-input ANDs, inputs with parameter probabilities, whose names become the input symbols).
// Not reachable from fzb or Python.
// Format: https://fmv.jku.at/aiger/FORMAT; AIGER 1.9: https://fmv.jku.at/papers/BiereHeljankoWieringa-FMV-TR-11-2.pdf

#include "api/ids.h"
#include "api/options.h"
#include "api/result.h"
#include "io/descriptor.h"
#include "ir/handle.h"

#include <iosfwd>

namespace fuzzybits::io::backend::fuzzybits::aiger {

struct read_output final {
    ir::handle model;
};

using aiger_read_result = api::result<read_output>;

[[nodiscard]] auto reader_endpoint_id() -> api::endpoint_id;
[[nodiscard]] auto writer_endpoint_id() -> api::endpoint_id;
[[nodiscard]] auto reader_descriptor() -> io::reader_descriptor;
[[nodiscard]] auto writer_descriptor() -> io::writer_descriptor;

[[nodiscard]] auto read(std::istream &input) -> aiger_read_result;
[[nodiscard]] auto read(std::istream &input, api::option_set const &options) -> aiger_read_result;
[[nodiscard]] auto read(io::read_request const &request) -> io::read_result;

[[nodiscard]] auto write(ir::handle const &model, std::ostream &output) -> io::write_result;
[[nodiscard]] auto write(ir::handle const &model, std::ostream &output, io::write_request const &request) -> io::write_result;

} // namespace fuzzybits::io::backend::fuzzybits::aiger
