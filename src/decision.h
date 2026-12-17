#pragma once

#include "wasm_symbol.h"

#include <algorithm>
#include <cstdint>
#include <string>

struct llama_context;
struct llama_model;

// Typed decision models (TypeSafe System One, llama.cpp /v1/systemone).
// The model answers each question in one forward pass; no token is generated.
// See docs/README-decision-models.md.
void run_decision() WASM_SYMBOL_EXPORTED("canister_update run_decision");
// The whole request in one update call: it yields to itself between steps.
void run_decision_full()
    WASM_SYMBOL_EXPORTED("canister_update run_decision_full");

// kev stored states, below .canister_cache/<caller>/sessions/<scope>/:
// remove a scope with all its files, and pin a state so that neither the
// caps nor the cleanup timer remove it before until_ns (IC time).
void remove_decision_scope()
    WASM_SYMBOL_EXPORTED("canister_update remove_decision_scope");
void pin_decision_state()
    WASM_SYMBOL_EXPORTED("canister_update pin_decision_state");
void unpin_decision_state()
    WASM_SYMBOL_EXPORTED("canister_update unpin_decision_state");

// Whether `file` is a stored decision state, or its stamp or pin file, that is
// pinned at now_ns (used by the cleanup timer)
bool decision_state_pinned(const std::string &file, uint64_t now_ns);

// Removes a stored decision state with its stamp and pin files
void remove_decision_state(const std::string &state_path);

// Where a laya pass over several steps keeps the hidden state between them,
// chosen at load_model with --decision-pass-store (a canister option, not a
// llama.cpp arg): file (default), a per-principal file next to the request's
// answers; memory, one slot in the heap, for a single tenant.
enum class decision_pass_store { file, memory };

// Moves --decision-pass-store <file|memory> from argv into store, and shrinks
// argc. Returns false, with error set, on another value.
bool take_decision_args(int &argc, char **argv, decision_pass_store &store,
                        std::string &error);

// A cost that grows linearly, fixed + rate * x, fitted on two measurements:
// the one with the smallest x and the one with the largest.
struct cost_line {
  double x_lo = 0, y_lo = 0, x_hi = 0, y_hi = 0; // x_hi = 0: none measured

  bool known() const { return x_hi > 0; }
  void measured(double x, double y) {
    if (!known() || x < x_lo) {
      x_lo = x;
      y_lo = y;
    }
    if (!known() || x >= x_hi) {
      x_hi = x;
      y_hi = y;
    }
  }
  // the fitted cost, 0 when nothing is measured yet
  double raw(double x) const {
    if (!known()) {
      return 0;
    }
    double rate = y_hi / x_hi; // one measurement: no fixed part, which over-
    double fixed = 0;          // estimates any larger x
    if (x_hi > x_lo) {
      rate = std::max(0.0, (y_hi - y_lo) / (x_hi - x_lo));
      fixed = std::max(0.0, y_lo - rate * x_lo);
    }
    return fixed + rate * x;
  }
  // with a margin of 10%
  double estimate(double x) const { return 1.1 * raw(x); }
};

// The instructions of a window of a laya pass (see answer_laya) over n
// tokens: `enc` its encoder layers (x = n * layers), `head` the final norm and
// the decision head (x = n), measured on this model since it was loaded. A
// window that runs both splits its cost by what is known of either.
struct laya_cost {
  cost_line enc, head;

  bool known() const { return enc.known() && head.known(); }
  void measured(double n, int32_t layers, bool with_head, double y) {
    if (!with_head) {
      enc.measured(n * layers, y);
    } else if (layers == 0) {
      head.measured(n, y);
    } else if (enc.known()) {
      head.measured(n, std::max(0.0, y - enc.raw(n * layers)));
    } else if (head.known()) {
      enc.measured(n * layers, std::max(0.0, y - head.raw(n)));
    }
  }
  // 0 when what the window runs is not measured yet
  double estimate(double n, int32_t layers, bool with_head) const {
    if ((layers > 0 && !enc.known()) || (with_head && !head.known())) {
      return 0;
    }
    return (layers > 0 ? enc.estimate(n * layers) : 0) +
           (with_head ? head.estimate(n) : 0);
  }
};

// Lifecycle: load_model calls decision_init after a successful load, and
// icpp_free_model calls decision_reset.
void decision_init(const llama_model *model, llama_context *ctx,
                   decision_pass_store store);
void decision_reset();

// True when the loaded model is a decision model (of any decision type).
bool decision_model_loaded();
