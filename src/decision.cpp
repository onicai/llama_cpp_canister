// Typed decision models: run_decision.
//
// A port of the laya and kev paths of llama.cpp
// tools/server/server-decision.cpp (b11476), keeping its function names (init,
// parse, render, render_options, fill_task_laya, decision_kev_render,
// decision_kev_text, get_temperature, format_answer) so it can be diffed on each
// llama.cpp upgrade. Left out: images and the other decision types (they need
// models too large for a canister).
//
// laya (Julia-1, Laya) is a bidirectional encoder: one forward pass over the
// whole prompt per question. A pass that does not fit one update call runs in
// windows of encoder layers over several calls, keeping the hidden state
// between them (see answer_laya and decision_pass_store). kev (Kev-0.8B)
// is causal and its prompt starts with the state, so the state is a prefix: it
// is ingested over as many calls as needed into a per-principal session file
// (the same mechanism as run_update's prompt cache), and every question then
// only decodes its own tokens on top of it. A later request about the same
// state reuses the stored one.
//
// julia2 (Julia-2, Julia-2-Flash) is not in llama.cpp. It stores the state as
// kev does, and reads the scores from its own readout at the last token, so a
// question can be decoded over several calls too (see decode_question). The
// kev_ / KEV_ names of the stored state cover both.
//
// Two canister rules shape the code (see README-contributors-guide.md):
// - A C++ throw traps the canister. Upstream throws on every invalid input; here
//   every input check returns an error message instead, and common_json values
//   are type-checked before get<T>() (which throws on a mismatch).
// - The decision template is NOT built with common_chat_template: its
//   constructor runs jinja::caps_get(), which executes the template with dummy
//   chat inputs and relies on catching the resulting exception.
//
// A request can need several update calls: each call answers the pending
// questions that fit the per-call token budget (max_tokens_update, the same
// setting that protects run_update) and returns the answers so far plus the ids
// still pending. The answers so far are kept in a per-principal file next to
// the prompt caches, so the prompt-cache cleanup timer (once started) covers
// them.

#include "decision.h"

#include "auth.h"
#include "cache_cleanup.h"
#include "http.h"
#include "ic_api.h"
#include "main_.h"
#include "max_tokens.h"
#include "promptcache.h"
#include "run.h"
#include "utils.h"

// "common/" prefix: a bare "common.h" resolves to ggml/src/ggml-cpu/common.h,
// which comes earlier on the include path (same for unicode.h in utils.cpp)
#include "common/common.h"
#include "common/jinja/lexer.h"
#include "common/jinja/parser.h"
#include "common/jinja/runtime.h"
#include "common/json.h"
#include "llama-ext.h"
#include "llama.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

void log_line(const std::string &msg) {
  std::cout << "llama_cpp: run_decision - " << msg << std::endl;
}

// A scope is a sub-directory of the caller's sessions/ directory (a gateway
// passes one per end user), so it must not be able to leave it.
const size_t MAX_SCOPE_SIZE = 63;

std::string check_scope(const std::string &scope) {
  const bool ok =
      !scope.empty() && scope.size() <= MAX_SCOPE_SIZE &&
      std::all_of(scope.begin(), scope.end(), [](unsigned char c) {
        return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-';
      });
  return ok ? ""
            : "scope: '" + scope.substr(0, MAX_SCOPE_SIZE + 1) +
                  "' must be 1-" + std::to_string(MAX_SCOPE_SIZE) +
                  " characters of a-z, 0-9 and -";
}

// A state key is the hex name of a stored state (state_hash)
std::string check_state_key(const std::string &key) {
  const bool ok = !key.empty() && key.size() <= 16 &&
                  std::all_of(key.begin(), key.end(), [](unsigned char c) {
                    return (c >= 'a' && c <= 'f') || (c >= '0' && c <= '9');
                  });
  return ok ? "" : "state_key: '" + key.substr(0, 17) + "' is not a state key";
}

// The name of a decision file below the caller's sessions/ directory
std::string scoped(const std::string &scope, const std::string &name) {
  return scope.empty() ? name : scope + "/" + name;
}

std::string billions(uint64_t n) {
  std::ostringstream oss;
  oss.precision(2);
  oss << std::fixed << n / 1e9 << " B";
  return oss.str();
}

enum decision_question_type {
  DECISION_QUESTION_CHOICE, // the order is the column of the laya head output
  DECISION_QUESTION_SCORE,
  DECISION_QUESTION_NOUL,
};

const char *decision_question_type_name(decision_question_type type) {
  switch (type) {
  case DECISION_QUESTION_CHOICE:
    return "choice";
  case DECISION_QUESTION_SCORE:
    return "score";
  case DECISION_QUESTION_NOUL:
    return "noul";
  }
  return "";
}

struct decision_option {
  std::string key;
  std::string description; // empty: not provided (null for the template)
};

struct decision_question {
  std::string id;
  decision_question_type type;
  std::string instructions;
  std::vector<decision_option> options;  // in the order of the model outputs
  std::vector<std::string> option_names; // the request's key of each option
};

struct decision_answer {
  std::string id;
  decision_question_type type;
  std::string choice;
  double score = 0.0;
  double yes = 0.0;
  double confidence = 0.0;
  std::vector<std::pair<std::string, double>> probabilities;
};

// The hidden state of a laya pass between two steps, after `layer` of its
// encoder layers
struct laya_checkpoint {
  std::string path; // the memory store keeps the path of the file store
  std::string question_id;
  int32_t layer = 0;
  int32_t n_tokens = 0;
  std::vector<float> hidden; // n_tokens x n_embd
};

// The decision setup of the loaded model. Lives in the Orthogonally Persisted
// heap together with the model; rebuilt by decision_init on every load_model.
struct decision_context {
  common_decision_type type = COMMON_DECISION_TYPE_NONE;
  std::string error; // why a decision model cannot be used, if it cannot

  const llama_vocab *vocab = nullptr;
  std::string tmpl_source;
  std::shared_ptr<jinja::program> tmpl; // the "systemone" template

  std::map<std::string, float> temperatures; // "<type>" or "<type>.<bucket>"
  size_t n_options_max = 0;

  llama_token token_marker = LLAMA_TOKEN_NULL;
  llama_token token_sep = LLAMA_TOKEN_NULL;
  std::string text_marker;
  size_t max_head_tokens = 0; // question + options
  size_t max_option_tokens = 48;

  // kev: the state is a prefix that ends at token_state_end; the scores are
  // the dot product of a q (at the last token) and a k (at each marker), each
  // n_pointer wide
  llama_token token_state_end = LLAMA_TOKEN_NULL;
  int32_t n_pointer = 0;

  // julia-2 (Julia-2, Julia-2-Flash): the state is a prefix, as in kev. The
  // score of option i is output i of the model's readout, at the last token.
  // llama.cpp does not know this type: `type` is UNKNOWN.
  bool julia2 = false;

  // the state is a prefix that is stored, and shared by the questions
  bool stores_state() const {
    return type == COMMON_DECISION_TYPE_KEV || julia2;
  }

  // laya: the encoder layers, run in windows by a pass that does not fit one
  // step, the head's blocks, and the width of the hidden state between them
  int32_t n_layer_enc = 0;
  int32_t n_layer_head = 0;
  int32_t n_embd = 0;
  laya_cost cost;
  decision_pass_store pass_store = decision_pass_store::file;
  laya_checkpoint pass_slot; // the memory store
  // laya: this load of the model, in its pass files: a pass file of an
  // earlier load_model is not continued, even of a model with the same
  // identity (the identity does not cover the weights)
  uint64_t load_id = 0;
};

decision_context g_decision;

std::string decision_meta_str(const llama_model *model,
                              const std::string &key) {
  char buf[256];
  const int32_t n =
      llama_model_meta_val_str(model, key.c_str(), buf, sizeof(buf));
  return n < 0 ? "" : std::string(buf);
}

// The decision type in a Julia-2 GGUF (scripts/convert_julia_2.py)
const char *const JULIA2_TYPE = "supersoniclabs-julia-2";
const std::string JULIA2_STATE_HEADER = "### State\n";

// The token of a special token's text, LLAMA_TOKEN_NULL if it is not one token
llama_token single_token(const llama_vocab *vocab, const std::string &text) {
  const std::vector<llama_token> toks =
      common_tokenize(vocab, text, false, true);
  return toks.size() == 1 ? toks[0] : LLAMA_TOKEN_NULL;
}

//
// model-specific setup (upstream: server_decision_context::init)
//

void init(decision_context &d, const llama_model *model, llama_context *ctx,
          decision_pass_store pass_store) {
  d = decision_context(); // the model can be reloaded
  d.pass_store = pass_store;
  // the IC time, and a count for loads at the same time (native tests)
  static uint64_t n_loads = 0;
  d.load_id = IC_API::time() + ++n_loads;

  const common_decision_type model_type = common_get_decision_type(model);
  if (model_type == COMMON_DECISION_TYPE_NONE) {
    return;
  }
  d.type = model_type;

  const std::string prefix =
      decision_meta_str(model, "general.architecture") + ".decision.";
  const std::string type_name = decision_meta_str(model, prefix + "type");

  d.julia2 = type_name == JULIA2_TYPE;

  if (model_type != COMMON_DECISION_TYPE_LAYA && !d.stores_state()) {
    d.error = "decision model type '" + type_name +
              "' is not supported by llama_cpp_canister (supported: laya, "
              "e.g. Julia-1.5 and Laya, kev, e.g. Kev-0.8B, and " +
              JULIA2_TYPE + ", Julia-2 and Julia-2-Flash)";
    return;
  }

  d.vocab = llama_model_get_vocab(model);

  const char *tmpl_src = llama_model_chat_template(model, "systemone");
  if (tmpl_src == nullptr) {
    d.error = "decision model has no \"systemone\" template";
    return;
  }
  jinja::lexer lexer;
  jinja::lexer_result lexer_res = lexer.tokenize(tmpl_src);
  d.tmpl =
      std::make_shared<jinja::program>(jinja::parse_from_tokens(lexer_res));
  d.tmpl_source = lexer_res.source;

  const std::string prefix_temp = prefix + "temperature.";
  for (int32_t i = 0; i < llama_model_meta_count(model); i++) {
    char key[256];
    char val[64];
    if (llama_model_meta_key_by_index(model, i, key, sizeof(key)) < 0 ||
        !string_starts_with(key, prefix_temp)) {
      continue;
    }
    if (llama_model_meta_val_str_by_index(model, i, val, sizeof(val)) < 0) {
      continue;
    }
    const float temp = std::strtof(val, nullptr);
    if (temp <= 0.0f) {
      d.error =
          std::string("invalid decision temperature: ") + key + " = " + val;
      return;
    }
    d.temperatures[key + prefix_temp.size()] = temp;
  }

  d.n_options_max = 255;

  if (d.julia2) {
    // one output per option code
    d.n_options_max = llama_model_n_embd_out(model);
    if (d.n_options_max == (size_t)llama_model_n_embd(model)) {
      d.error = "decision model has no readout";
      return;
    }
    if (ctx == nullptr) {
      return; // the load fails
    }
    // llama.cpp does this for the decision types it knows
    llama_set_embeddings(ctx, true);
  } else if (model_type == COMMON_DECISION_TYPE_KEV) {
    // the hidden state of an option is read at the token that ends it
    d.token_marker = single_token(d.vocab, "<|box_end|>");
    d.token_state_end = single_token(d.vocab, "<|fim_middle|>");
    if (d.token_marker == LLAMA_TOKEN_NULL ||
        d.token_state_end == LLAMA_TOKEN_NULL) {
      d.error = "decision model has no <|box_end|> or <|fim_middle|> token";
      return;
    }
    const int32_t n_embd_out = llama_model_n_embd_out(model);
    if (n_embd_out % 2 != 0 || n_embd_out == llama_model_n_embd(model)) {
      d.error = "decision model has no pointer head";
      return;
    }
    d.n_pointer = n_embd_out / 2;
  } else {
    d.token_marker = llama_vocab_mask(d.vocab);
    d.token_sep = llama_vocab_sep(d.vocab);
    if (d.token_marker == LLAMA_TOKEN_NULL || d.token_sep == LLAMA_TOKEN_NULL) {
      d.error = "decision model has no mask or sep token";
      return;
    }
    d.text_marker = common_token_to_piece(d.vocab, d.token_marker, true);

    d.max_head_tokens = std::strtoul(
        decision_meta_str(model, prefix + "max_head_tokens").c_str(), nullptr,
        10);
    if (d.max_head_tokens == 0) {
      d.error = "decision model has no valid max_head_tokens";
      return;
    }
    d.n_layer_head = std::strtol(
        decision_meta_str(model, prefix + "block_count").c_str(), nullptr, 10);
    d.n_layer_enc = llama_model_n_layer(model) - d.n_layer_head;
    d.n_embd = llama_model_n_embd(model);
    if (d.n_layer_head <= 0 || d.n_layer_enc <= 0) {
      d.error = "decision model has no valid decision.block_count";
      return;
    }
  }
  std::cout << "llama_cpp: decision_init - decision model '"
            << decision_meta_str(model, "general.name") << "', type "
            << type_name << ", systemone template, " << d.temperatures.size()
            << " softmax temperatures"
            << (d.max_head_tokens
                    ? ", max_head_tokens " + std::to_string(d.max_head_tokens) +
                          ", " + std::to_string(d.n_layer_enc) +
                          " encoder layers, pass store " +
                          (d.pass_store == decision_pass_store::memory
                               ? "memory"
                               : "file")
                : d.julia2 ? ", readout of " + std::to_string(d.n_options_max)
                           : ", pointer head " + std::to_string(d.n_pointer))
            << std::endl;
}

//
// request parsing (upstream: parse_questions, from the flat Candid tables)
//

struct decision_request {
  std::string state_label; // "Text" or "Json"
  std::string state_text;
  std::string state_json;
  std::vector<std::string> q_ids;
  std::vector<std::string> q_kinds;
  std::vector<std::string> q_instructions;
  std::vector<std::string> o_question_ids;
  std::vector<std::string> o_keys;
  std::vector<std::string> o_descriptions;
  std::optional<std::string> scope; // a sub-directory for the caller's files
};

// True when a JSON value is nested COMMON_RECURSIVE_LIMIT levels or deeper.
// Upstream's recursive walkers (decision_replace_text, decision_kev_render)
// throw at that depth (llama.cpp #30242), and a throw traps the canister, so
// the state is checked once here, before it is walked, without recursing past
// the limit.
static bool json_too_deep(const common_json &val, int depth = 0) {
  if (depth >= COMMON_RECURSIVE_LIMIT) {
    return true;
  }
  if (val.is_array() || val.is_object()) {
    for (auto it = val.begin(); it != val.end(); ++it) {
      if (json_too_deep(it.value(), depth + 1)) {
        return true;
      }
    }
  }
  return false;
}

// Returns an error message, empty when the request is valid.
std::string parse(const decision_context &d, const decision_request &req,
                  common_json &state,
                  std::vector<decision_question> &questions) {
  if (req.state_label == "Json") {
    state = common_json::parse_no_throw(req.state_json);
    if (state.is_discarded()) {
      return "state: Json is not valid JSON";
    }
    if (state.is_null()) {
      return "state: must not be null";
    }
    if (json_too_deep(state)) {
      return "state: JSON is nested more than " +
             std::to_string(COMMON_RECURSIVE_LIMIT) + " levels deep";
    }
  } else {
    state = common_json(req.state_text);
  }

  if (req.q_ids.empty()) {
    return "questions: must not be empty";
  }
  std::map<std::string, size_t> index;
  for (size_t i = 0; i < req.q_ids.size(); i++) {
    const std::string &id = req.q_ids[i];
    if (id.empty()) {
      return "questions: id must not be empty";
    }
    if (index.count(id)) {
      return "questions." + id + ": duplicate id";
    }
    index[id] = i;
    decision_question q;
    q.id = id;
    q.instructions = req.q_instructions[i];
    const std::string &kind = req.q_kinds[i];
    q.type = kind == "choice"  ? DECISION_QUESTION_CHOICE
             : kind == "score" ? DECISION_QUESTION_SCORE
                               : DECISION_QUESTION_NOUL;
    questions.push_back(q);
  }

  // the option rows, per question, in request order
  std::vector<std::vector<decision_option>> rows(questions.size());
  for (size_t j = 0; j < req.o_keys.size(); j++) {
    const auto it = index.find(req.o_question_ids[j]);
    if (it == index.end()) {
      return "options: question_id '" + req.o_question_ids[j] +
             "' is not a question id";
    }
    rows[it->second].push_back({req.o_keys[j], req.o_descriptions[j]});
  }

  for (size_t i = 0; i < questions.size(); i++) {
    decision_question &q = questions[i];
    const std::vector<decision_option> &opts = rows[i];
    const std::string err = "questions." + q.id + ": ";
    std::set<std::string> keys;
    for (const auto &o : opts) {
      if (o.key.empty()) {
        return err + "an option key must not be empty";
      }
      if (!keys.insert(o.key).second) {
        return err + "duplicate option key '" + o.key + "'";
      }
    }

    if (q.type == DECISION_QUESTION_CHOICE) {
      if (opts.empty()) {
        return err + "a choice question needs at least one option";
      }
      for (const auto &o : opts) {
        q.options.push_back(o);
        q.option_names.push_back(o.key);
      }
    } else if (q.type == DECISION_QUESTION_SCORE) {
      if (opts.size() < 2 || opts.size() > 10) {
        return err + "a score question needs 2 to 10 levels";
      }
      // upstream: the levels are an array, keys are their index and the level
      // text is the description
      for (size_t l = 0; l < opts.size(); l++) {
        q.options.push_back({std::to_string(l), opts[l].description.empty()
                                                    ? opts[l].key
                                                    : opts[l].description});
        q.option_names.push_back(opts[l].key);
      }
    } else {
      // noul: options are [false, true]; descriptions are optional rows
      std::string desc_false, desc_true;
      for (const auto &o : opts) {
        if (o.key == "false") {
          desc_false = o.description;
        } else if (o.key == "true") {
          desc_true = o.description;
        } else {
          return err + "a noul option key must be 'true' or 'false'";
        }
      }
      q.options = {{"false", desc_false}, {"true", desc_true}};
      if (d.julia2) { // the order it was trained with
        std::swap(q.options[0], q.options[1]);
      }
      q.option_names = {q.options[0].key, q.options[1].key};
    }

    if (q.options.size() > d.n_options_max) {
      return err + "too many options (" + std::to_string(q.options.size()) +
             "), this model supports at most " +
             std::to_string(d.n_options_max);
    }
  }
  return "";
}

//
// prompt
//

// replace text in all strings of a JSON value
common_json decision_replace_text(const common_json &val,
                                  const std::string &search,
                                  const std::string &replace) {
  if (val.is_string()) {
    std::string str = val.get<std::string>();
    string_replace_all(str, search, replace);
    return common_json(str);
  }
  if (val.is_array()) {
    common_json out = common_json::array();
    for (auto it = val.begin(); it != val.end(); ++it) {
      out.push_back(decision_replace_text(it.value(), search, replace));
    }
    return out;
  }
  if (val.is_object()) {
    common_json out = common_json::object();
    for (const auto &[key, item] : val.items()) {
      out[key] = decision_replace_text(item, search, replace);
    }
    return out;
  }
  return val;
}

// kev flattens a JSON value into text, the keys of an object are kept as
// labels (kev/api.py: render)
std::string decision_kev_render(const common_json &val, int indent = 0) {
  const std::string pad(2 * indent, ' ');
  if (val.is_null()) {
    return "";
  }
  if (val.is_string()) {
    return val.get<std::string>();
  }
  if (val.is_boolean()) {
    return val.get<bool>() ? "True" : "False";
  }
  if (val.is_array()) {
    std::string out;
    for (auto it = val.begin(); it != val.end(); ++it) {
      const std::string text = decision_kev_render(it.value(), indent + 1);
      out +=
          (out.empty() ? "" : "\n") + pad + "- " +
          text.substr(std::min(text.size(), text.find_first_not_of(" \t\n\r")));
    }
    return out;
  }
  if (val.is_object()) {
    std::string out;
    for (const auto &[key, item] : val.items()) {
      const bool is_nested = item.is_object() || item.is_array();
      out += (out.empty() ? "" : "\n") + pad + key +
             (is_nested ? ":\n" : ": ") +
             decision_kev_render(item, is_nested ? indent + 1 : 0);
    }
    return out;
  }
  return val.dump();
}

// kev text input: special tokens written in the text must not be parsed as
// such. Upstream replaces <\|([A-Za-z0-9_]+)\|> by <\xC2\xA6$1\xC2\xA6> with
// std::regex; this scan does the same without regex (recursion, stack depth).
std::string decision_kev_text(const common_json &val) {
  const std::string text = decision_kev_render(val);
  const std::string bar = "\xC2\xA6";
  std::string out;
  size_t i = 0;
  while (i < text.size()) {
    if (text.compare(i, 2, "<|") == 0) {
      size_t j = i + 2;
      while (j < text.size() &&
             (std::isalnum((unsigned char)text[j]) || text[j] == '_')) {
        j++;
      }
      if (j > i + 2 && text.compare(j, 2, "|>") == 0) {
        out += "<" + bar + text.substr(i + 2, j - i - 2) + bar + ">";
        i = j + 2;
        continue;
      }
    }
    out += text[i++];
  }
  return out;
}

common_json render_options(const decision_context &d,
                           const decision_question &question) {
  const bool kev = d.type == COMMON_DECISION_TYPE_KEV;
  common_json options = common_json::array();
  for (const auto &opt : question.options) {
    common_json option = common_json::object();
    option["key"] = kev ? common_json(decision_kev_text(common_json(opt.key)))
                        : common_json(opt.key);
    option["description"] =
        opt.description.empty()
            ? common_json(nullptr)
            : common_json(kev ? decision_kev_text(common_json(opt.description))
                              : opt.description);
    options.push_back(option);
  }
  return options;
}

std::string render(const decision_context &d, const common_json &state,
                   const decision_question &question) {
  // the template is given raw JSON values, it serializes the ones that are not
  // strings
  common_json inp = common_json::object();
  inp["id"] = common_json(question.id);
  inp["type"] = common_json(decision_question_type_name(question.type));
  inp["instructions"] = common_json(question.instructions);
  inp["state"] = state;
  inp["options"] = render_options(d, question);

  // the kev template only takes text
  if (d.type == COMMON_DECISION_TYPE_KEV) {
    inp["state"] = common_json(decision_kev_text(state));
    inp["instructions"] =
        common_json(decision_kev_text(common_json(question.instructions)));
  }

  // the input must not contain the marker of the options
  if (!d.text_marker.empty()) {
    inp = decision_replace_text(inp, d.text_marker, " ");
  }
  inp["images"] = common_json::array();

  jinja::context ctx(d.tmpl_source);
  jinja::global_from_json(ctx, inp, false);
  jinja::runtime runtime(ctx);
  const jinja::value results = runtime.execute(*d.tmpl);
  return jinja::runtime::gather_string_parts(results)->as_string().str();
}

// the prompt is: [cls] question [sep] ([marker] option)* [sep] state [sep]
// options and question are cut to fit max_head_tokens, the same way the model
// was trained. Returns an error message, empty on success.
std::string fill_task_laya(const decision_context &d,
                           std::vector<llama_token> &tokens,
                           const decision_question &question,
                           std::vector<int32_t> &out_markers) {
  const size_t n_options = question.options.size();

  std::vector<size_t> markers;
  for (size_t i = 0; i < tokens.size(); i++) {
    if (tokens[i] == d.token_marker) {
      markers.push_back(i);
    }
  }
  const std::string invalid = "unexpected layout of the decision prompt";
  if (markers.size() != n_options || markers[0] < 2 ||
      tokens[markers[0] - 1] != d.token_sep || tokens.back() != d.token_sep) {
    return invalid;
  }
  const size_t head_end = markers[0] - 1;
  const size_t opts_end =
      std::find(tokens.begin() + markers.back(), tokens.end(), d.token_sep) -
      tokens.begin();
  if (opts_end + 1 >= tokens.size()) {
    return invalid;
  }

  // marker + text of each option
  std::vector<std::vector<llama_token>> options;
  size_t n_options_tokens = 0;
  auto set_max = [&](size_t n_max) {
    n_options_tokens = 0;
    for (auto &opt : options) {
      opt.resize(std::min(opt.size(), n_max));
      n_options_tokens += opt.size();
    }
  };
  for (size_t i = 0; i < n_options; i++) {
    const size_t end = i + 1 < n_options ? markers[i + 1] : opts_end;
    options.emplace_back(tokens.begin() + markers[i], tokens.begin() + end);
  }
  set_max(d.max_option_tokens + 1);
  if (n_options_tokens + 16 > d.max_head_tokens) {
    // too many or too long options, shrink them evenly
    set_max(std::max((size_t)4, (d.max_head_tokens -
                                 std::min(d.max_head_tokens, (size_t)16)) /
                                    n_options));
  }
  const size_t n_question_max =
      std::max((size_t)8, d.max_head_tokens -
                              std::min(d.max_head_tokens, n_options_tokens));

  std::vector<llama_token> out;
  out.push_back(tokens[0]);
  out.insert(out.end(), tokens.begin() + 1,
             tokens.begin() + std::min(head_end, 1 + n_question_max));
  out.push_back(d.token_sep);
  for (const auto &opt : options) {
    out_markers.push_back(out.size());
    out.insert(out.end(), opt.begin(), opt.end());
  }
  out.insert(out.end(), tokens.begin() + opts_end, tokens.end());
  tokens = std::move(out);
  return "";
}

// the prompt is: [fim_prefix] state [fim_middle] instructions
// ([box_start] option [box_end])* [fim_suffix]. An option is read at its end
// token, the question at the last token. Returns an error message, empty on
// success.
std::string fill_task_kev(const decision_context &d,
                          const std::vector<llama_token> &tokens,
                          const decision_question &question,
                          std::vector<int32_t> &out_markers,
                          int32_t &out_pointer, size_t &out_state_end) {
  const auto state_end =
      std::find(tokens.begin(), tokens.end(), d.token_state_end);
  if (state_end == tokens.end()) {
    return "unexpected layout of the decision prompt";
  }
  out_state_end = state_end - tokens.begin();
  for (size_t i = out_state_end; i < tokens.size(); i++) {
    if (tokens[i] == d.token_marker) {
      out_markers.push_back(i);
    }
  }
  if (out_markers.size() != question.options.size()) {
    return "unexpected layout of the decision prompt";
  }
  out_pointer = tokens.size() - 1;
  return "";
}

// The prompt is: "### State\n" state question, where the question starts with
// "\n\n### Question (". State and question are tokenized apart, as Julia-2's own
// runtime does for several questions on one state. The state can hold any text,
// so the question is found by rendering it with an empty state. out_state is
// the same for every question of a request: it is only filled when empty.
// Returns an error message, empty on success.
std::string split_prompt_julia2(const decision_context &d,
                                const common_json &state,
                                const decision_question &question,
                                std::string &out_state,
                                std::string &out_question) {
  const std::string empty = render(d, common_json(std::string()), question);
  if (!string_starts_with(empty, JULIA2_STATE_HEADER)) {
    return "unexpected layout of the decision prompt";
  }
  out_question = empty.substr(JULIA2_STATE_HEADER.size());
  if (!out_state.empty()) {
    return "";
  }
  const std::string prompt = render(d, state, question);
  if (out_question.empty() ||
      !string_starts_with(prompt, JULIA2_STATE_HEADER) ||
      !string_ends_with(prompt, out_question)) {
    return "unexpected layout of the decision prompt";
  }
  out_state = prompt.substr(0, prompt.size() - out_question.size());
  return "";
}

// llama_process for a decode, with the error llama_decode returned for a batch
// over the context's n_batch: common_batch aborts (a trap) on one, see
// README-contributors-guide.md, "The next upgrade".
int32_t decode_batch(llama_context *ctx, common_batch &batch) {
  if (batch.size() > (int32_t)llama_n_batch(ctx)) {
    return -1;
  }
  return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
}

// One forward pass over tokens[begin, end), the first of them at position pos0.
// With `output`, every token is an output: llama.cpp requires that for an
// embeddings context (it overrides a partial selection, with a warning).
// Without, the tokens only reach the memory: the state prefix of kev and
// julia-2, and the start of a julia-2 question. Returns an error message.
std::string decode_range(llama_context *ctx,
                         const std::vector<llama_token> &tokens, size_t begin,
                         size_t end, llama_pos pos0, bool output) {
  common_batch batch(ctx);
  for (size_t i = begin; i < end; i++) {
    batch.add(tokens[i], pos0 + (i - begin), 0, output);
  }
  const int32_t rc = decode_batch(ctx, batch);
  return rc == 0 ? "" : "llama_process failed with code " + std::to_string(rc);
}

std::string read_scores(llama_context *ctx, const decision_context &d,
                        const std::vector<int32_t> &markers, int32_t column,
                        int32_t pointer, std::vector<float> &scores);

// One forward pass over tokens, at positions pos0 + i. The score of each
// option is read at its marker: the embeddings output in the column of the
// question type (laya), or the scaled dot product of the q at the pointer with
// the k at the marker (kev, pointer >= 0). Returns an error message.
std::string decode(llama_context *ctx, const decision_context &d,
                   const std::vector<llama_token> &tokens, llama_pos pos0,
                   const std::vector<int32_t> &markers, int32_t column,
                   int32_t pointer, std::vector<float> &scores) {
  const std::string error =
      decode_range(ctx, tokens, 0, tokens.size(), pos0, true);
  return error.empty() ? read_scores(ctx, d, markers, column, pointer, scores)
                       : error;
}

// julia-2: the scores of the options, the first outputs of the readout at token
// i of the last forward pass. Returns an error message.
std::string read_readout(llama_context *ctx, int32_t i,
                         std::vector<float> &scores) {
  const float *embd = llama_get_embeddings_ith(ctx, i);
  if (embd == nullptr) {
    return "failed to get the readout of the question";
  }
  std::copy(embd, embd + scores.size(), scores.begin());
  return "";
}

// The scores of the last forward pass, read at the option markers (see
// decode). Returns an error message.
std::string read_scores(llama_context *ctx, const decision_context &d,
                        const std::vector<int32_t> &markers, int32_t column,
                        int32_t pointer, std::vector<float> &scores) {
  const float *embd_q =
      pointer >= 0 ? llama_get_embeddings_ith(ctx, pointer) : nullptr;
  if (pointer >= 0 && embd_q == nullptr) {
    return "failed to get the embeddings of the question";
  }
  for (const int32_t marker : markers) {
    const float *embd = llama_get_embeddings_ith(ctx, marker);
    if (embd == nullptr) {
      return "failed to get the embeddings of an option";
    }
    if (pointer < 0) {
      scores.push_back(embd[column]);
      continue;
    }
    float dot = 0.0f;
    for (int32_t i = 0; i < d.n_pointer; i++) {
      dot += embd_q[i] * embd[d.n_pointer + i];
    }
    scores.push_back(dot / sqrtf((float)d.n_pointer));
  }
  return "";
}

//
// answer
//

float get_temperature(const decision_context &d,
                      const decision_question &question) {
  const size_t n = question.options.size();
  const std::string type_name = decision_question_type_name(question.type);

  // the temperature can depend on the number of options, the buckets are the
  // ones used to fit it
  const std::string bucket = n <= 2    ? "2"
                             : n <= 5  ? "3_5"
                             : n <= 10 ? "6_10"
                                       : "11";
  for (const auto &name : {type_name + "." + bucket, type_name}) {
    const auto it = d.temperatures.find(name);
    if (it != d.temperatures.end()) {
      return it->second;
    }
  }
  return 1.0f;
}

// confidence formulas are the ones published by TypeSafe

double decision_confidence_choice(const std::vector<double> &probs) {
  if (probs.size() < 2) {
    return 1.0;
  }
  const double uniform = 1.0 / probs.size();
  const double p_max = *std::max_element(probs.begin(), probs.end());
  return std::max(0.0, (p_max - uniform) / (1.0 - uniform));
}

double decision_confidence_score(const std::vector<double> &probs) {
  if (probs.size() < 2) {
    return 1.0;
  }
  const size_t n = probs.size();
  const size_t mode =
      std::max_element(probs.begin(), probs.end()) - probs.begin();

  // mean distance to the mode, relative to the one of a uniform distribution
  // around its center
  double dist = 0.0;
  double dist_uniform = 0.0;
  for (size_t i = 0; i < n; i++) {
    dist += probs[i] * std::fabs((double)i - (double)mode);
    dist_uniform += std::fabs((double)i - (n - 1) / 2.0) / n;
  }
  return std::max(0.0, 1.0 - dist / dist_uniform);
}

decision_answer format_answer(const decision_context &d,
                              const decision_question &question,
                              const std::vector<float> &scores) {
  const size_t n = scores.size();

  // softmax over the outputs (laya has one variant)
  const float temperature = get_temperature(d, question);
  const float score_max = *std::max_element(scores.begin(), scores.end());
  std::vector<double> probs(n);
  double sum = 0.0;
  for (size_t i = 0; i < n; i++) {
    probs[i] = std::exp((double)(scores[i] - score_max) / temperature);
    sum += probs[i];
  }
  for (auto &p : probs) {
    p /= sum;
  }

  decision_answer answer;
  answer.id = question.id;
  answer.type = question.type;
  for (size_t i = 0; i < n; i++) {
    answer.probabilities.push_back({question.option_names[i], probs[i]});
  }

  if (question.type == DECISION_QUESTION_NOUL) {
    for (size_t i = 0; i < n; i++) {
      if (question.options[i].key == "true") {
        answer.yes = probs[i];
      }
    }
  } else if (question.type == DECISION_QUESTION_CHOICE) {
    const size_t best =
        std::max_element(probs.begin(), probs.end()) - probs.begin();
    answer.choice = question.option_names[best];
    answer.confidence = decision_confidence_choice(probs);
  } else {
    double expected = 0.0;
    for (size_t i = 0; i < n; i++) {
      expected += i * probs[i];
    }
    answer.score = expected;
    answer.confidence = decision_confidence_score(probs);
  }
  return answer;
}

//
// answers of a request kept between calls
//

// The loaded model, as far as its answers are concerned: the answers kept
// between calls are only valid for the model that computed them.
std::string model_identity(const llama_model *model) {
  return prompt_cache_model_id() + "|" +
         decision_meta_str(model, "general.name") + "|" +
         std::to_string(llama_model_n_params(model));
}

// FNV-1a over length-prefixed fields, as hex
struct fnv1a {
  uint64_t h = 0xcbf29ce484222325ULL;
  void add(const std::string &s) {
    const std::string field = std::to_string(s.size()) + ":" + s;
    for (const char c : field) {
      h = (h ^ (uint8_t)c) * 0x100000001b3ULL;
    }
  }
  std::string hex() const {
    std::ostringstream oss;
    oss << std::hex << h;
    return oss.str();
  }
};

// FNV-1a over the model and the request, so a re-sent request finds its
// earlier answers, and only when the same model is still loaded
std::string request_hash(const std::string &model_id,
                         const decision_request &req) {
  fnv1a f;
  auto add = [&f](const std::string &s) { f.add(s); };
  add(model_id);
  add(req.scope.value_or(""));
  add(req.state_label);
  add(req.state_label == "Json" ? req.state_json : req.state_text);
  for (size_t i = 0; i < req.q_ids.size(); i++) {
    add(req.q_ids[i]);
    add(req.q_kinds[i]);
    add(req.q_instructions[i]);
  }
  for (size_t j = 0; j < req.o_keys.size(); j++) {
    add(req.o_question_ids[j]);
    add(req.o_keys[j]);
    add(req.o_descriptions[j]);
  }
  return f.hex();
}

// FNV-1a over the model, the context's session layout and the state tokens:
// the name of a stored state. The file also holds the tokens, so a
// collision is detected when it is loaded.
std::string state_hash(const std::string &model_id,
                       const std::vector<llama_token> &state) {
  fnv1a f;
  f.add(model_id);
  f.add(prompt_cache_layout_id());
  std::string ids;
  for (const llama_token t : state) {
    ids += std::to_string(t) + ",";
  }
  f.add(ids);
  return f.hex();
}

common_json answer_to_json(const decision_answer &a) {
  common_json j = common_json::object();
  j["id"] = common_json(a.id);
  j["type"] = common_json((int)a.type);
  j["choice"] = common_json(a.choice);
  j["score"] = common_json(a.score);
  j["yes"] = common_json(a.yes);
  j["confidence"] = common_json(a.confidence);
  common_json probs = common_json::array();
  for (const auto &[key, p] : a.probabilities) {
    common_json kp = common_json::object();
    kp["key"] = common_json(key);
    kp["p"] = common_json(p);
    probs.push_back(kp);
  }
  j["probabilities"] = probs;
  return j;
}

// The file is written by this canister only; still, every value is
// type-checked because a get<T>() mismatch would throw (= trap).
bool answer_from_json(const common_json &j, decision_answer &a) {
  if (!j.is_object() || !j.contains("id") || !j.at("id").is_string() ||
      !j.contains("type") || !j.at("type").is_number_integer() ||
      !j.contains("choice") || !j.at("choice").is_string() ||
      !j.contains("probabilities") || !j.at("probabilities").is_array()) {
    return false;
  }
  for (const char *k : {"score", "yes", "confidence"}) {
    if (!j.contains(k) || !j.at(k).is_number()) {
      return false;
    }
  }
  const int type = j.at("type").get<int>();
  if (type < DECISION_QUESTION_CHOICE || type > DECISION_QUESTION_NOUL) {
    return false;
  }
  a.id = j.at("id").get<std::string>();
  a.type = (decision_question_type)type;
  a.choice = j.at("choice").get<std::string>();
  a.score = j.at("score").get<double>();
  a.yes = j.at("yes").get<double>();
  a.confidence = j.at("confidence").get<double>();
  const common_json &probs = j.at("probabilities");
  for (auto it = probs.begin(); it != probs.end(); ++it) {
    const common_json &kp = it.value();
    if (!kp.is_object() || !kp.contains("key") || !kp.at("key").is_string() ||
        !kp.contains("p") || !kp.at("p").is_number()) {
      return false;
    }
    a.probabilities.push_back(
        {kp.at("key").get<std::string>(), kp.at("p").get<double>()});
  }
  return true;
}

// Answers stored by earlier calls of the same request; empty if none (or if
// the file is unreadable, which only costs recomputing them).
std::map<std::string, decision_answer> load_answers(const std::string &path) {
  std::map<std::string, decision_answer> answers;
  std::ifstream in(path);
  if (!in) {
    return answers;
  }
  std::stringstream ss;
  ss << in.rdbuf();
  const common_json j = common_json::parse_no_throw(ss.str());
  if (j.is_discarded() || !j.is_array()) {
    return answers;
  }
  for (auto it = j.begin(); it != j.end(); ++it) {
    decision_answer a;
    if (!answer_from_json(it.value(), a)) {
      return {};
    }
    answers[a.id] = a;
  }
  return answers;
}

bool save_answers(const std::string &path,
                  const std::map<std::string, decision_answer> &answers) {
  common_json j = common_json::array();
  for (const auto &[id, a] : answers) {
    j.push_back(answer_to_json(a));
  }
  std::ofstream out(path, std::ios::trunc);
  if (!out) {
    return false;
  }
  out << j.dump();
  return bool(out);
}

// One readable log line per answered question (shown by icp canister logs)
std::string describe(const decision_answer &a, uint64_t n_tokens) {
  std::ostringstream oss;
  oss.precision(2);
  oss << std::fixed << a.id << " (" << decision_question_type_name(a.type)
      << ", " << n_tokens << " tokens) -> ";
  if (a.type == DECISION_QUESTION_NOUL) {
    oss << (a.yes >= 0.5 ? "yes" : "no") << " (p(yes)=" << a.yes << ")";
  } else {
    const auto best = std::max_element(
        a.probabilities.begin(), a.probabilities.end(),
        [](const auto &x, const auto &y) { return x.second < y.second; });
    if (a.type == DECISION_QUESTION_SCORE) {
      oss << "score " << a.score << ", ";
    }
    oss << best->first << " (p=" << best->second
        << ", confidence=" << a.confidence << ")";
  }
  return oss.str();
}

//
// wire
//

void send_error(IC_API &ic_api, const std::string &msg) {
  ic_api.to_wire(CandidTypeVariant{
      "Err", CandidTypeVariant{"Other", CandidTypeText{msg}}});
}

// The DecisionKind labels, in .did order.
CandidTypeVariant kind_template() {
  CandidTypeVariant v;
  v.append("choice", CandidTypeNull{});
  v.append("score", CandidTypeNull{});
  v.append("noul", CandidTypeNull{});
  return v;
}

// kev: how much of the state is stored, and its name
struct kev_progress {
  std::optional<uint64_t> n_state;
  std::optional<uint64_t> n_remaining;
  std::optional<std::string> state_key;
};

// Replies Ok with the answers so far, what is pending, the progress of a stored
// state, and the instructions of the whole call.
void send_result(IC_API &ic_api,
                 const std::vector<decision_question> &questions,
                 const std::map<std::string, decision_answer> &answers,
                 uint64_t input_tokens, const std::vector<std::string> &pending,
                 const kev_progress &progress) {
  std::vector<std::string> a_ids, a_kinds, a_choice;
  std::vector<double> a_score, a_yes, a_confidence;
  std::vector<std::string> p_question_ids, p_keys;
  std::vector<double> p_probability;
  for (const auto &q : questions) { // request order
    const auto it = answers.find(q.id);
    if (it == answers.end()) {
      continue;
    }
    const decision_answer &a = it->second;
    a_ids.push_back(a.id);
    a_kinds.push_back(decision_question_type_name(a.type));
    a_choice.push_back(a.choice);
    a_score.push_back(a.score);
    a_yes.push_back(a.yes);
    a_confidence.push_back(a.confidence);
    for (const auto &[key, p] : a.probabilities) {
      p_question_ids.push_back(a.id);
      p_keys.push_back(key);
      p_probability.push_back(p);
    }
  }

  CandidTypeRecord r_answers;
  r_answers.append("id", CandidTypeVecText{a_ids});
  r_answers.append("kind", CandidTypeVecVariant{kind_template(), a_kinds});
  r_answers.append("choice", CandidTypeVecText{a_choice});
  r_answers.append("score", CandidTypeVecFloat64{a_score});
  r_answers.append("yes", CandidTypeVecFloat64{a_yes});
  r_answers.append("confidence", CandidTypeVecFloat64{a_confidence});

  CandidTypeRecord r_probabilities;
  r_probabilities.append("question_id", CandidTypeVecText{p_question_ids});
  r_probabilities.append("key", CandidTypeVecText{p_keys});
  r_probabilities.append("probability", CandidTypeVecFloat64{p_probability});

  CandidTypeRecord r_out;
  r_out.append("answers", CandidTypeVecRecord{r_answers});
  r_out.append("probabilities", CandidTypeVecRecord{r_probabilities});
  r_out.append("input_tokens", CandidTypeNat64{input_tokens});
  r_out.append("pending", CandidTypeVecText{pending});
  r_out.append("state_tokens", CandidTypeOptNat64{progress.n_state});
  r_out.append("state_tokens_remaining",
               CandidTypeOptNat64{progress.n_remaining});
  r_out.append("state_key", CandidTypeOptText{progress.state_key});
  // the work done by this call, over all its messages, read last (null in
  // native builds)
  const uint64_t instructions = call_instruction_counter();
  r_out.append("instructions",
               CandidTypeOptNat64{instructions
                                      ? std::optional<uint64_t>(instructions)
                                      : std::nullopt});
  ic_api.to_wire(CandidTypeVariant{"Ok", r_out});
}

// A pending question, ready to decode. laya: the whole prompt, pointer -1;
// kev: the question suffix after the state prefix, markers and pointer
// relative to it; julia-2: the question suffix.
struct task {
  const decision_question *q;
  std::vector<llama_token> tokens;
  std::vector<int32_t> markers;
  int32_t pointer = -1;
};

// The state prefix is decoded without the embeddings output (no outputs
// at all). The context persists across calls, so the flag is restored on
// every exit.
struct embeddings_off {
  llama_context *ctx;
  explicit embeddings_off(llama_context *c) : ctx(c) {
    llama_set_embeddings(ctx, false);
  }
  embeddings_off(const embeddings_off &) = delete;
  embeddings_off &operator=(const embeddings_off &) = delete;
  ~embeddings_off() { llama_set_embeddings(ctx, true); }
};

std::string instructions_note(uint64_t i0, uint64_t i1, uint64_t n_tokens) {
  if (i1 <= i0) {
    return "";
  }
  std::string note = ", " + billions(i1 - i0) + " instructions";
  if (n_tokens > 0) {
    note += " (" + billions((i1 - i0) / n_tokens) + " per token)";
  }
  return note;
}

// The scores of a forward pass and the softmax temperature, for the log
std::string scores_note(const decision_context &d, const decision_question &q,
                        const std::vector<float> &scores) {
  std::ostringstream oss;
  oss.precision(2);
  oss << std::fixed << ", scores [";
  const size_t n_max = 20; // a long list would push the rest out of the log
  for (size_t k = 0; k < std::min(scores.size(), n_max); k++) {
    oss << (k ? ", " : "") << scores[k];
  }
  oss << (scores.size() > n_max ? ", ..." : "")
      << "], softmax T=" << get_temperature(d, q);
  return oss.str();
}

// After a yield the message is a reply callback, with a limit of 38B: the
// limit of every step of run_decision_full after its first.
const uint64_t DECISION_CALLBACK_INSTRUCTIONS = 34000000000ULL;

// a * b, or UINT64_MAX when that does not fit
uint64_t saturating_mul(uint64_t a, uint64_t b) {
  return b != 0 && a > UINT64_MAX / b ? UINT64_MAX : a * b;
}

// The store of a laya pass between steps (see decision_pass_store): a file,
// or the one slot in the heap. A checkpoint is the hidden state of one
// question: a request answers its questions in order, one at a time.
const uint32_t LAYA_PASS_MAGIC = 0x7361706c; // "lpas"
const uint32_t LAYA_PASS_VERSION = 2;

// The pass at path, if it is the one of question `id` over n tokens, saved
// since the model was loaded. Reads only what that pass can hold.
bool pass_load(const decision_context &d, const std::string &path,
               const std::string &id, int32_t n, laya_checkpoint &cp) {
  if (d.pass_store == decision_pass_store::memory) {
    if (d.pass_slot.path != path) {
      return false;
    }
    cp = d.pass_slot;
    return cp.question_id == id && cp.n_tokens == n;
  }
  std::ifstream f(path, std::ios::binary);
  uint32_t magic = 0, version = 0, id_size = 0;
  uint64_t load_id = 0;
  int32_t n_embd = 0;
  f.read((char *)&magic, sizeof(magic));
  f.read((char *)&version, sizeof(version));
  f.read((char *)&load_id, sizeof(load_id));
  f.read((char *)&cp.layer, sizeof(cp.layer));
  f.read((char *)&cp.n_tokens, sizeof(cp.n_tokens));
  f.read((char *)&n_embd, sizeof(n_embd));
  f.read((char *)&id_size, sizeof(id_size));
  if (!f || magic != LAYA_PASS_MAGIC || version != LAYA_PASS_VERSION ||
      load_id != d.load_id || n_embd != d.n_embd || cp.n_tokens != n ||
      id_size != id.size()) {
    return false;
  }
  cp.question_id.resize(id_size);
  f.read(cp.question_id.data(), id_size);
  cp.hidden.resize(size_t(cp.n_tokens) * n_embd);
  f.read((char *)cp.hidden.data(), cp.hidden.size() * sizeof(float));
  cp.path = path;
  return bool(f) && cp.question_id == id;
}

bool pass_save(decision_context &d, const laya_checkpoint &cp) {
  if (d.pass_store == decision_pass_store::memory) {
    d.pass_slot = cp;
    return true;
  }
  std::ofstream f(cp.path, std::ios::binary | std::ios::trunc);
  const uint32_t id_size = cp.question_id.size();
  f.write((const char *)&LAYA_PASS_MAGIC, sizeof(LAYA_PASS_MAGIC));
  f.write((const char *)&LAYA_PASS_VERSION, sizeof(LAYA_PASS_VERSION));
  f.write((const char *)&d.load_id, sizeof(d.load_id));
  f.write((const char *)&cp.layer, sizeof(cp.layer));
  f.write((const char *)&cp.n_tokens, sizeof(cp.n_tokens));
  f.write((const char *)&d.n_embd, sizeof(d.n_embd));
  f.write((const char *)&id_size, sizeof(id_size));
  f.write(cp.question_id.data(), id_size);
  f.write((const char *)cp.hidden.data(), cp.hidden.size() * sizeof(float));
  f.close(); // a write that fails at close fails the save
  return bool(f);
}

void pass_drop(decision_context &d, const std::string &path) {
  if (d.pass_slot.path == path) {
    d.pass_slot = laya_checkpoint();
  }
  std::error_code ec;
  std::filesystem::remove(path, ec);
}

// One window of a laya pass: encoder layers [start, end) over the tokens of
// t, from the tokens (start 0) or from `hidden`, the hidden state after layer
// start - 1. With the head (end is then the last encoder layer, and start may
// be too: the head alone), it runs the final norm and the decision head and
// reads the scores; without, it replaces `hidden` with the hidden state after
// it. Returns an error message.
std::string run_window(llama_context *ctx, const decision_context &d,
                       const task &t, int32_t start, int32_t end,
                       bool with_head, std::vector<float> &hidden,
                       std::vector<float> &scores) {
  const int32_t n = t.tokens.size();
  // every entry is an output, see decode. From the tokens (start 0), or from
  // the rows of `hidden`, n_embd floats each.
  // An embedding entry takes one position per M-RoPE section (common_batch
  // reads n_pos of them): all i, as for a text token.
  common_batch batch(ctx);
  for (int32_t i = 0; i < n; i++) {
    if (start == 0) {
      batch.add(t.tokens[i], i, 0, true);
    } else {
      const llama_pos pos[GGML_MROPE_SECTIONS] = {i, i, i, i};
      batch.add_embd(
          {hidden.data() + size_t(i) * d.n_embd, 1, size_t(d.n_embd)}, pos, 0,
          true);
    }
  }
  // set for every pass: the context keeps them, and only a laya model has
  // them. Another window or type re-plans the compute buffer, the same one does
  // not. The head runs only for the type of this question: the one column of
  // the scores that read_scores reads.
  llama_set_layer_window(ctx, start, with_head ? -1 : end);
  if (with_head) {
    llama_set_decision_type(ctx, t.q->type);
  }
  const int32_t rc = decode_batch(ctx, batch);
  if (rc != 0) {
    return "llama_process failed with code " + std::to_string(rc);
  }
  if (with_head) {
    return read_scores(ctx, d, t.markers, t.q->type, -1, scores);
  }
  const float *out = llama_get_layer_window_out(ctx);
  if (out == nullptr) {
    return "no hidden state after layer " + std::to_string(end - 1);
  }
  hidden.assign(out, out + size_t(n) * d.n_embd);
  return "";
}

// The tokens of the head probe (see answer_laya)
const int32_t LAYA_HEAD_PROBE_TOKENS = 32;

// Measures the head of the loaded model alone, on a hidden state of zeros of
// up to LAYA_HEAD_PROBE_TOKENS tokens; the scores are not used. Returns an
// error message.
std::string probe_head(llama_context *ctx, decision_context &d, int32_t n,
                       decision_question_type type) {
  const int32_t m = std::min(n, LAYA_HEAD_PROBE_TOKENS);
  const std::vector<float> zeros(size_t(m) * d.n_embd, 0.0f);
  common_batch batch(ctx);
  for (int32_t i = 0; i < m; i++) {
    const llama_pos pos[GGML_MROPE_SECTIONS] = {i, i, i, i}; // see run_window
    batch.add_embd({zeros.data() + size_t(i) * d.n_embd, 1, size_t(d.n_embd)},
                   pos, 0, true);
  }
  llama_set_layer_window(ctx, d.n_layer_enc, -1);
  llama_set_decision_type(ctx, type);
  const uint64_t i0 = instruction_counter();
  const int32_t rc = decode_batch(ctx, batch);
  const uint64_t i1 = instruction_counter();
  if (rc != 0) {
    return "llama_process of the head probe failed with code " +
           std::to_string(rc);
  }
  d.cost.measured(m, 0, true, double(i1 - i0));
  log_line("the decision head of " + std::to_string(m) + " tokens" +
           instructions_note(i0, i1, 0));
  return "";
}

// laya: one forward pass over the whole prompt per question, in request order.
// Returns an error message.
//
// A pass that does not fit what is left of this call runs in windows of
// encoder layers, and of the decision head, over calls, keeping the hidden
// state between them in the pass store at pass_path: the next call continues
// it. It gets the same scores as one pass: the windows run the same operations
// on the same values. A pass that a call can run whole waits for the next call
// instead, unless this call has run nothing yet.
//
// What fits: the token budget counts a window of k encoder layers over n
// tokens as n * k / n_layer_enc tokens (the head as none). max_instructions > 0
// keeps the call under it, by the measured cost of windows (laya_cost). Before
// the first measurement on this model, a pass starts with a window of one
// encoder layer, and the head is measured on a probe of a few tokens. 0 runs
// every window that fits the budget.
std::string answer_laya(llama_context *ctx, decision_context &d,
                        const std::string &pass_path,
                        const std::vector<task> &tasks, uint64_t budget,
                        uint64_t max_instructions,
                        std::map<std::string, decision_answer> &answers,
                        std::vector<std::string> &pending,
                        uint64_t &input_tokens, uint64_t &layer_tokens,
                        uint64_t &windows) {
  const bool guard_on = max_instructions > 0 && instruction_counter() > 0;
  const int32_t n_layer = d.n_layer_enc;
  auto fits = [&](double cost) {
    return instruction_counter() + cost <= max_instructions;
  };
  // the encoder layers from `start` that fit this call (0: none)
  auto layers_that_fit = [&](int32_t n, int32_t start, uint64_t used) {
    int32_t layers = n_layer - start;
    if (budget > 0) {
      layers = std::min<uint64_t>(layers,
                                  (saturating_mul(budget, n_layer) - used) / n);
    }
    if (guard_on) {
      if (!d.cost.enc.known()) {
        return std::min(layers, 1);
      }
      while (layers > 0 && !fits(d.cost.estimate(n, layers, false))) {
        layers--;
      }
    }
    return layers;
  };
  auto fits_a_call = [&](int32_t n) {
    return (budget == 0 || uint64_t(n) <= budget) &&
           (!guard_on || (d.cost.known() && d.cost.estimate(n, n_layer, true) <=
                                                max_instructions));
  };

  uint64_t used = 0; // n * layers of the windows of this call
  for (const auto &t : tasks) {
    if (!pending.empty()) {
      pending.push_back(t.q->id);
      continue;
    }
    const int32_t n = t.tokens.size();
    if (guard_on && !d.cost.head.known()) {
      const std::string error = probe_head(ctx, d, n, t.q->type);
      if (!error.empty()) {
        return "questions." + t.q->id + ": " + error;
      }
    }
    // the head runs over every token in one window: when that cannot fit a
    // step, no window schedule answers the question
    const double head = d.cost.estimate(n, 0, true);
    if (guard_on && head > DECISION_CALLBACK_INSTRUCTIONS) {
      pass_drop(d, pass_path);
      return "questions." + t.q->id + ": " + std::to_string(n) +
             " tokens: its decision head needs about " +
             billions(uint64_t(head)) +
             " instructions, more than a message has; shorten the state";
    }
    laya_checkpoint cp;
    int32_t start = 0; // n_layer: the head is left
    if (pass_load(d, pass_path, t.q->id, n, cp) && cp.layer > 0 &&
        cp.layer <= n_layer) {
      start = cp.layer;
      log_line(t.q->id + ": continues its pass after " + std::to_string(start) +
               " of " + std::to_string(n_layer) + " encoder layers");
    } else {
      cp = laya_checkpoint();
      cp.path = pass_path;
      cp.question_id = t.q->id;
      cp.n_tokens = n;
    }
    std::vector<float> scores;
    bool ran = false;
    bool answered = false;
    while (!answered) {
      int32_t layers = 0;
      bool with_head = true;
      if (start < n_layer) {
        layers = layers_that_fit(n, start, used);
        // a pass that a call can run whole waits for the next call, unless
        // this call has not run anything yet
        if (layers == 0 ||
            (start == 0 && layers < n_layer && used > 0 && fits_a_call(n))) {
          break;
        }
        with_head = start + layers == n_layer &&
                    (!guard_on || (d.cost.known() &&
                                   fits(d.cost.estimate(n, layers, true))));
      } else if (guard_on && !fits(head)) {
        break;
      }
      const int32_t end = start + layers;
      if (layers == n_layer) {
        log_line(t.q->id + ": prompt from the model's systemone template, " +
                 std::to_string(n) + " tokens, " +
                 std::to_string(t.markers.size()) + " option markers");
      }
      const uint64_t i0 = instruction_counter();
      const std::string error =
          run_window(ctx, d, t, start, end, with_head, cp.hidden, scores);
      const uint64_t i1 = instruction_counter();
      if (!error.empty()) {
        return "questions." + t.q->id + ": " + error;
      }
      if (guard_on) {
        d.cost.measured(n, layers, with_head, double(i1 - i0));
      }
      std::string what = "the decision head";
      if (layers == n_layer && with_head) {
        what = "one forward pass";
      } else if (layers > 0) {
        what = "encoder layers " + std::to_string(start) + ".." +
               std::to_string(end) + " of " + std::to_string(n_layer) +
               (with_head ? " and the head" : "");
      }
      log_line(t.q->id + ": " + what + instructions_note(i0, i1, 0) +
               (with_head ? scores_note(d, *t.q, scores) : ""));
      used += uint64_t(n) * layers;
      start = end;
      ran = true;
      answered = with_head;
      windows++;
    }
    if (!answered) {
      if (ran) {
        cp.layer = start;
        if (!pass_save(d, cp)) {
          return "questions." + t.q->id + ": failed to save its pass to " +
                 pass_path;
        }
      }
      pending.push_back(t.q->id);
      continue;
    }
    pass_drop(d, pass_path);
    answers[t.q->id] = format_answer(d, *t.q, scores);
    log_line(describe(answers[t.q->id], n));
  }
  layer_tokens = used;
  input_tokens = (used + n_layer - 1) / n_layer;
  return "";
}

// A stored state (kev, julia-2) is ~20 MB. A principal keeps at most
// max_decision_states_per_scope per scope (and without one), and the canister
// at most max_decision_states over all principals and scopes (see
// cache_cleanup.h). Pinned states count toward neither. The prompt-cache
// cleanup timer, once an operator starts it, also removes unpinned states
// whose last ingestion (mtime) is older than its TTL.

// The files of a stored state, and of a julia-2 question that is decoded over
// several steps: the state and the question's tokens so far, until it is
// answered. The second never pushes out the first (see evict_old_states).
const std::string STATE_PREFIX = "decision-state-";
const std::string QUESTION_PREFIX = "decision-question-";

bool is_state_file(const std::filesystem::path &p,
                   const std::string &prefix = STATE_PREFIX) {
  const std::string name = p.filename().string();
  return string_starts_with(name, prefix) && string_ends_with(name, ".session");
}

// Appends the unpinned stored states in `dir` (not in its sub-directories),
// other than `keep`, with their mtime; with QUESTION_PREFIX, the checkpoints of
// questions instead.
void collect_unpinned_states(
    const std::filesystem::path &dir, const std::string &keep,
    const std::string &prefix, uint64_t now_ns,
    std::vector<std::pair<std::filesystem::file_time_type, std::string>>
        &states) {
  namespace fs = std::filesystem;
  std::error_code ec;
  for (fs::directory_iterator it(dir, ec), end; !ec && it != end;
       it.increment(ec)) {
    const std::string path = it->path().string();
    if (!is_state_file(it->path(), prefix) || path == keep ||
        decision_state_pinned(path, now_ns)) {
      continue;
    }
    std::error_code ec_time;
    const auto mtime = fs::last_write_time(it->path(), ec_time);
    if (!ec_time) {
      states.emplace_back(mtime, path);
    }
  }
}

// Removes the oldest of `states` until at most `n_keep` remain. n_keep is a
// nat64 setting, compared before it is narrowed to the (wasm32) size_t.
void remove_oldest(
    std::vector<std::pair<std::filesystem::file_time_type, std::string>>
        &states,
    uint64_t n_keep) {
  if (states.size() <= n_keep) {
    return;
  }
  std::sort(states.begin(), states.end());
  for (size_t i = 0; i + size_t(n_keep) < states.size(); i++) {
    remove_decision_state(states[i].second);
    log_line("state: removed the older stored state " + states[i].second);
  }
}

// Makes room for `keep`, a state about to be stored (or the checkpoint of a
// question with QUESTION_PREFIX, capped apart): removes the oldest unpinned
// states of its directory (by mtime), then the oldest over the whole
// canister, so that with `keep` at most max_decision_states_per_scope remain
// in its directory and max_decision_states in the canister (0 = no limit).
void evict_old_states(const std::string &keep, const std::string &prefix) {
  namespace fs = std::filesystem;
  const uint64_t now_ns = IC_API::time();
  std::vector<std::pair<fs::file_time_type, std::string>> states;
  if (g_max_decision_states_per_scope != 0) {
    collect_unpinned_states(fs::path(keep).parent_path(), keep, prefix, now_ns,
                            states);
    remove_oldest(states, g_max_decision_states_per_scope - 1);
  }

  if (g_max_decision_states == 0) {
    return; // no limit
  }
  // .canister_cache/<principal>/sessions/ and its <scope>/ sub-directories
  states.clear();
  std::error_code ec;
  for (fs::directory_iterator p(".canister_cache", ec), end; !ec && p != end;
       p.increment(ec)) {
    const fs::path sessions = p->path() / "sessions";
    collect_unpinned_states(sessions, keep, prefix, now_ns, states);
    std::error_code ec_s;
    for (fs::directory_iterator s(sessions, ec_s); !ec_s && s != end;
         s.increment(ec_s)) {
      std::error_code ec_dir;
      if (s->is_directory(ec_dir) && !ec_dir) {
        collect_unpinned_states(s->path(), keep, prefix, now_ns, states);
      }
    }
  }
  remove_oldest(states, g_max_decision_states - 1);
}

// The IC ends an update call at 40 B instructions, and a trap loses all of its
// work: a state that does not fit would then be retried forever. answer_kev
// stops before it would pass this, and leaves the rest pending; so does
// answer_laya in a first message, after its first pass. Native builds count no
// instructions, so there is no guard there.
const uint64_t KEV_INSTRUCTIONS_MAX = 36000000000ULL;

// The state is decoded in steps of this many tokens, aligned to multiples of
// it, so the steps are the same however the calls are split (for a token
// budget that is a multiple of it), and a call can stop between any two.
const size_t KEV_STEP = 8;

// Instructions per token grow with the tokens already in the memory, at a rate
// that depends on the attention setup. Measured on the local replica (per
// token at 0 / ~550 / ~2000 tokens), with a margin:
// - -fa off, f32 KV cache: 1.42 / 1.45 / 1.60 B -> 0.15 M more per token
// - -fa off, f16 KV cache: 1.42 / 1.76 B        -> 0.8 M
// - flash attention on:    1.42 / 2.05 B        -> 1.3 M
// A call that measures more uses that instead. The estimate must not rely on
// what earlier calls learned: a trap rolls that back, and would repeat.
double kev_rate_estimate(size_t n_kv) {
  const std::string layout = prompt_cache_layout_id();
  const double slope = layout.find("fa=1") != std::string::npos     ? 1.3e6
                       : layout.find("tk=f32") != std::string::npos ? 1.5e5
                                                                    : 8e5;
  return 1.45e9 + slope * n_kv;
}

// Saving / loading the stored state, per byte of it (measured: 0.05-0.08 to
// save, ~0.03 to load), with a margin
const double KEV_SAVE_PER_BYTE = 0.1;
const double KEV_LOAD_PER_BYTE = 0.05;

// The instructions to save a state, given the bytes of the file it grew from
double kev_save_cost(uintmax_t bytes) {
  return KEV_SAVE_PER_BYTE * std::max<double>(bytes, 25.0 * 1024 * 1024);
}

// Stops a kev step before `max` instructions: it measures the cost per token
// and keeps room to save the state.
struct kev_guard {
  const bool on = instruction_counter() > 0;
  uint64_t max = KEV_INSTRUCTIONS_MAX; // the limit of this call's message
  double rate = 0.0; // the highest instructions per token measured this call

  void measured(uint64_t i0, uint64_t i1, size_t n_tokens) {
    if (on && n_tokens > 0) {
      rate = std::max(rate, double(i1 - i0) / n_tokens);
    }
  }
  double per_token(size_t n_kv) const {
    return std::max(rate, kev_rate_estimate(n_kv));
  }
  // whether `cost` more instructions keep this call within the limit
  bool fits(double cost) const {
    return !on || instruction_counter() + cost <= max;
  }
};

// The tokens of a stored state, read from the header of its session file
// (magic, version, token count, tokens) without loading the state itself.
bool read_stored_tokens(const std::string &path, size_t n_max,
                        std::vector<llama_token> &tokens) {
  std::ifstream in(path, std::ios::binary);
  uint32_t magic = 0, version = 0, n_tokens = 0;
  in.read(reinterpret_cast<char *>(&magic), sizeof(magic));
  in.read(reinterpret_cast<char *>(&version), sizeof(version));
  in.read(reinterpret_cast<char *>(&n_tokens), sizeof(n_tokens));
  if (!in || magic != LLAMA_SESSION_MAGIC || version != LLAMA_SESSION_VERSION ||
      n_tokens > n_max) {
    return false;
  }
  tokens.resize(n_tokens);
  in.read(reinterpret_cast<char *>(tokens.data()),
          n_tokens * sizeof(llama_token));
  return bool(in);
}

// A state that grows by appending (a log with a new day, a game's move list)
// starts with a state stored earlier. Returns the principal's stored state
// with the longest token list that is a prefix of `state`, other than `path`
// itself, written by this build for the loaded model and context layout; ""
// if there is none.
std::string find_stored_prefix(const std::string &path,
                               const std::vector<llama_token> &state) {
  namespace fs = std::filesystem;
  std::string best;
  size_t n_best = 0;
  std::error_code ec;
  for (fs::directory_iterator it(fs::path(path).parent_path(), ec), end;
       !ec && it != end; it.increment(ec)) {
    const std::string candidate = it->path().string();
    if (!is_state_file(it->path()) || it->path() == fs::path(path) ||
        !prompt_cache_format_is_current(candidate)) {
      continue;
    }
    std::vector<llama_token> tokens;
    if (read_stored_tokens(candidate, state.size(), tokens) &&
        tokens.size() > n_best &&
        std::equal(tokens.begin(), tokens.end(), state.begin())) {
      best = candidate;
      n_best = tokens.size();
    }
  }
  return best;
}

std::vector<llama_token> join(std::vector<llama_token> a,
                              const std::vector<llama_token> &b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

// The size of a file, 0 if it does not exist
uintmax_t size_or_zero(const std::string &path) {
  std::error_code ec;
  const uintmax_t size = std::filesystem::file_size(path, ec);
  return ec ? 0 : size;
}

// Stores the memory and the first n tokens, which it holds, at `path`. Returns
// an error message.
std::string save_checkpoint(llama_context *ctx, const std::string &path,
                            const std::vector<llama_token> &tokens, size_t n,
                            const std::string &what) {
  const uint64_t i0 = instruction_counter();
  if (!llama_state_save_file(ctx, path.c_str(), tokens.data(), n)) {
    return "failed to save the " + what + " to " + path;
  }
  prompt_cache_write_format_stamp(path);
  const uint64_t i1 = instruction_counter();
  log_line(what + ": saved " + std::to_string(n) + " tokens, " +
           std::to_string(size_or_zero(path)) + " bytes" +
           instructions_note(i0, i1, 0));
  return "";
}

// julia-2: decodes the rest of one question, from the `done` tokens of `prompt`
// (the state and the question) that are in the memory, in steps of KEV_STEP
// tokens while the budget and the instruction limit allow. Reads the scores
// when it reaches the end; otherwise it stores the checkpoint at `path`, for
// which it keeps `save_cost` instructions. `done` becomes the tokens
// decoded so far. Returns an error message.
std::string decode_question(llama_context *ctx, const std::string &path,
                            const std::vector<llama_token> &prompt,
                            size_t n_state, uint64_t budget, double save_cost,
                            kev_guard &guard, size_t &done, uint64_t &used,
                            std::vector<float> &scores) {
  const size_t n = prompt.size();
  const size_t n_start = done;
  std::optional<embeddings_off> no_embd; // until the last step
  while (done < n && (budget == 0 || used < budget)) {
    // the steps count from the start of the question, as they do for the state
    size_t end =
        std::min(n, n_state + ((done - n_state) / KEV_STEP + 1) * KEV_STEP);
    if (budget > 0 && end - done > budget - used) {
      if (used > 0) {
        break; // whole steps: the answer does not depend on the calls
      }
      end = done + (size_t)(budget - used);
    }
    const bool last = end == n;
    if (!guard.fits(1.05 * (end - done) * guard.per_token(end) +
                    (last ? 0.0 : save_cost))) {
      break;
    }
    const uint64_t i0 = instruction_counter();
    std::string error;
    if (last) {
      no_embd.reset();
      error = decode_range(ctx, prompt, done, end, done, true);
      if (error.empty()) {
        error = read_readout(ctx, end - done - 1, scores);
      }
    } else {
      if (!no_embd) no_embd.emplace(ctx);
      error = decode_range(ctx, prompt, done, end, done, false);
    }
    const uint64_t i1 = instruction_counter();
    if (!error.empty()) {
      return error;
    }
    log_line("question: tokens " + std::to_string(done - n_state) + ".." +
             std::to_string(end - n_state) + " of " +
             std::to_string(n - n_state) +
             instructions_note(i0, i1, end - done));
    guard.measured(i0, i1, end - done);
    used += end - done;
    done = end;
  }
  no_embd.reset();
  if (done == n || done == n_start) {
    return "";
  }

  if (size_or_zero(path) == 0) {
    evict_old_states(path, QUESTION_PREFIX);
  }
  return save_checkpoint(ctx, path, prompt, done, "question");
}

// kev and julia-2: ingest the state prefix into a per-principal session file
// across calls (the checkpoint), then answer questions from that checkpoint.
// The file is only written while the state is ingested: a question changes the
// memory, and a recurrent memory cannot be rolled back, so every question
// after the first one of a call re-loads the checkpoint.
// julia-2: a question that does not fit one call has a checkpoint of its own,
// at question_path, until it is answered. Returns an error message.
std::string answer_kev(llama_context *ctx, const decision_context &d,
                       const std::string &principal_id,
                       const std::string &scope, const std::string &model_id,
                       const std::string &question_path,
                       const std::vector<llama_token> &state,
                       const std::vector<task> &tasks, uint64_t budget,
                       uint64_t max_instructions,
                       std::map<std::string, decision_answer> &answers,
                       std::vector<std::string> &pending,
                       uint64_t &input_tokens, kev_progress &progress) {
  const size_t n_state = state.size();
  const std::string state_key = state_hash(model_id, state);
  std::string path, path_error;
  if (!get_canister_path_session(
          scoped(scope, STATE_PREFIX + state_key + ".session"), principal_id,
          path, path_error)) {
    return path_error;
  }
  llama_memory_t mem = llama_get_memory(ctx);
  kev_guard guard;
  guard.max = max_instructions;

  // --- the checkpoint so far. The in-heap memory is never trusted: another
  //     call (or principal) may have used the context since.
  std::string stale_msg;
  if (prompt_cache_discard_if_stale(path, stale_msg)) {
    log_line(stale_msg);
  }
  llama_memory_clear(mem, true);
  // Loads a stored state into the memory; true if it holds the start of `want`
  // (then n_cached is its length)
  size_t n_cached = 0;
  auto load = [&](const std::string &file,
                  const std::vector<llama_token> &want) {
    std::vector<llama_token> stored(llama_n_ctx(ctx));
    size_t n_stored = 0;
    const uint64_t i0 = instruction_counter();
    const bool ok =
        llama_state_load_file(ctx, file.c_str(), stored.data(), stored.size(),
                              &n_stored) &&
        n_stored <= want.size() &&
        std::equal(stored.begin(), stored.begin() + n_stored, want.begin());
    const uint64_t i1 = instruction_counter();
    if (!ok) {
      llama_memory_clear(mem, true);
      return false;
    }
    n_cached = n_stored;
    log_line("state: loaded " + std::to_string(n_cached) + "/" +
             std::to_string(want.size()) + " tokens from " + file +
             instructions_note(i0, i1, 0));
    return true;
  };

  // --- julia-2: a question that an earlier call decoded in part goes on from
  //     its own checkpoint, which holds the state too
  size_t n_resumed = 0; // tokens of the state and the question, 0 = none
  std::error_code ec_question;
  if (d.julia2 && !tasks.empty() &&
      std::filesystem::exists(question_path, ec_question)) {
    if (!prompt_cache_discard_if_stale(question_path, stale_msg) &&
        load(question_path, join(state, tasks.front().tokens)) &&
        n_cached > n_state &&
        n_cached < n_state + tasks.front().tokens.size()) {
      n_resumed = n_cached;
      n_cached = n_state;
    } else {
      remove_decision_state(question_path);
      llama_memory_clear(mem, true);
      n_cached = 0;
      log_line("question: discarded " + question_path + "; starting over");
    }
  }
  std::string loaded; // the file the memory was loaded from, if any
  std::error_code ec_size;
  if (n_resumed == 0 && std::filesystem::file_size(path, ec_size) > 0 &&
      !ec_size) {
    if (load(path, state)) {
      loaded = path;
    } else {
      remove_decision_state(path);
      log_line("state: discarded " + path +
               ", it does not hold this state; starting over");
    }
  }
  const bool new_file = loaded.empty() && n_resumed == 0;
  if (new_file) {
    // a grown state continues from the stored state it starts with
    const std::string prefix = find_stored_prefix(path, state);
    if (!prefix.empty() && load(prefix, state)) {
      loaded = prefix;
      log_line("state: continues the stored state " + prefix);
    }
  }

  // --- ingest the rest of the state, in steps of KEV_STEP tokens, while the
  //     token budget and the instruction limit allow (the save included)
  const double save_cost = kev_save_cost(size_or_zero(loaded));
  uint64_t used = 0;
  if (n_cached < n_state) {
    if (new_file) {
      evict_old_states(path, STATE_PREFIX);
    }
    const size_t n_start = n_cached;
    {
      embeddings_off no_embd(ctx);
      while (n_cached < n_state && (budget == 0 || used < budget)) {
        size_t end = std::min(n_state, (n_cached / KEV_STEP + 1) * KEV_STEP);
        if (budget > 0) {
          // bounded before it is narrowed to the (wasm32) size_t
          end = n_cached +
                (size_t)std::min<uint64_t>(end - n_cached, budget - used);
        }
        if (!guard.fits((end - n_cached) * guard.per_token(end) + save_cost)) {
          break;
        }
        const uint64_t i0 = instruction_counter();
        const std::string error =
            decode_range(ctx, state, n_cached, end, n_cached, false);
        const uint64_t i1 = instruction_counter();
        if (!error.empty()) {
          return error;
        }
        log_line("state: tokens " + std::to_string(n_cached) + ".." +
                 std::to_string(end) + " of " + std::to_string(n_state) +
                 instructions_note(i0, i1, end - n_cached));
        guard.measured(i0, i1, end - n_cached);
        used += end - n_cached;
        n_cached = end;
      }
    }
    if (n_cached == n_start) {
      return "the stored state is too large to add to it within one update "
             "call (" +
             std::to_string(n_cached) + " of " + std::to_string(n_state) +
             " tokens stored): use a smaller state or a smaller --ctx-size";
    }
    const std::string error =
        save_checkpoint(ctx, path, state, n_cached, "state");
    if (!error.empty()) {
      return error;
    }
  }
  progress.n_state = n_state;
  progress.n_remaining = n_state - n_cached;
  // a question can go on from its own checkpoint after its state was removed:
  // then there is no stored state to name
  if (size_or_zero(path) > 0) {
    progress.state_key = state_key;
  }
  input_tokens = used;
  if (n_cached < n_state) {
    for (const auto &t : tasks) {
      pending.push_back(t.q->id);
    }
    return "";
  }

  // --- answer questions from the checkpoint while they fit the budget and
  //     the instruction limit (a question is a few % dearer per token: every
  //     token is an output)
  const double reload_cost = KEV_LOAD_PER_BYTE * size_or_zero(path);
  // julia-2: the checkpoint of a question holds the state and more
  const double question_save_cost =
      kev_save_cost(std::max(size_or_zero(question_path), size_or_zero(path)));
  bool at_checkpoint = true;
  const auto reload = [&]() {
    llama_memory_clear(mem, true);
    // loading a file that does not exist throws: a trap in the canister
    return size_or_zero(path) > 0 && load(path, state) && n_cached == n_state;
  };
  const auto answer = [&](const task &t, uint64_t i0, uint64_t n_evaluated,
                          const std::vector<float> &scores) {
    const uint64_t n = t.tokens.size();
    log_line(t.q->id + ": " + std::to_string(n) + " tokens after the state" +
             instructions_note(i0, instruction_counter(), n_evaluated) +
             scores_note(d, *t.q, scores));
    answers[t.q->id] = format_answer(d, *t.q, scores);
    log_line(describe(answers[t.q->id], n));
  };
  for (const auto &t : tasks) {
    const uint64_t n = t.tokens.size();
    if (d.julia2) {
      if (!pending.empty() || (budget > 0 && used >= budget)) {
        pending.push_back(t.q->id);
        continue;
      }
      size_t done = n_resumed > 0 ? n_resumed : n_state;
      n_resumed = 0;
      // not worth it without room for a first step of the question; when the
      // state is gone, the next call stores it again
      if (!at_checkpoint &&
          (!guard.fits(reload_cost + question_save_cost +
                       1.05 * KEV_STEP * guard.per_token(n_state + KEV_STEP)) ||
           !reload())) {
        pending.push_back(t.q->id);
        continue;
      }
      at_checkpoint = false;
      std::vector<float> scores(t.q->options.size());
      const uint64_t used_before = used;
      const uint64_t i0 = instruction_counter();
      const std::vector<llama_token> prompt = join(state, t.tokens);
      const std::string error =
          decode_question(ctx, question_path, prompt, n_state, budget,
                          question_save_cost, guard, done, used, scores);
      if (!error.empty()) {
        return "questions." + t.q->id + ": " + error;
      }
      if (done < prompt.size()) {
        if (used == 0) {
          return "questions." + t.q->id + ": the stored state of " +
                 std::to_string(n_state) +
                 " tokens leaves no room for a question within one update "
                 "call: use a smaller state or a smaller --ctx-size";
        }
        pending.push_back(t.q->id);
        continue;
      }
      remove_decision_state(question_path);
      answer(t, i0, used - used_before, scores);
      continue;
    }
    const double cost = (at_checkpoint ? 0.0 : reload_cost) +
                        1.05 * n * guard.per_token(n_state + n);
    if (pending.empty() && used == 0 && !guard.fits(cost)) {
      return "questions." + t.q->id + ": " + std::to_string(n) +
             " tokens on a stored state of " + std::to_string(n_state) +
             " tokens need more instructions than one update call allows: "
             "use a shorter question or a smaller state";
    }
    if (!pending.empty() || (budget > 0 && used + n > budget) ||
        !guard.fits(cost)) {
      pending.push_back(t.q->id);
      continue;
    }
    if (!at_checkpoint && !reload()) {
      return "failed to re-load the stored state from " + path;
    }
    std::vector<float> scores;
    const uint64_t i0 = instruction_counter();
    const std::string error =
        decode(ctx, d, t.tokens, n_state, t.markers, 0, t.pointer, scores);
    const uint64_t i1 = instruction_counter();
    if (!error.empty()) {
      return "questions." + t.q->id + ": " + error;
    }
    at_checkpoint = false;
    guard.measured(i0, i1, n);
    used += n;
    answer(t, i0, n, scores);
  }
  input_tokens = used;
  return "";
}

} // namespace

bool take_decision_args(int &argc, char **argv, decision_pass_store &store,
                        std::string &error) {
  int kept = 0;
  for (int i = 0; i < argc; ++i) {
    if (std::string(argv[i]) != "--decision-pass-store") {
      argv[kept++] = argv[i];
      continue;
    }
    const std::string value = i + 1 < argc ? argv[++i] : "";
    if (value == "file") {
      store = decision_pass_store::file;
    } else if (value == "memory") {
      store = decision_pass_store::memory;
    } else {
      error = "--decision-pass-store: must be file or memory";
      return false;
    }
  }
  argc = kept;
  return true;
}

void decision_init(const llama_model *model, llama_context *ctx,
                   decision_pass_store store) {
  init(g_decision, model, ctx, store);
}

void decision_reset() { g_decision = decision_context(); }

// Whether the loaded model is a decision model.
bool decision_model_loaded() {
  return g_decision.type != COMMON_DECISION_TYPE_NONE;
}

namespace {

// Reads a run_decision request from the wire.
void decision_request_from_wire(IC_API &ic_api, decision_request &req) {
  CandidTypeVariant state{&req.state_label};
  state.append("Text", CandidTypeText{&req.state_text});
  state.append("Json", CandidTypeText{&req.state_json});

  CandidTypeVariant kind_template;
  kind_template.append("choice", CandidTypeNull{});
  kind_template.append("score", CandidTypeNull{});
  kind_template.append("noul", CandidTypeNull{});

  CandidTypeRecord r_questions;
  r_questions.append("id", CandidTypeVecText{&req.q_ids});
  r_questions.append("kind",
                     CandidTypeVecVariant{&kind_template, &req.q_kinds});
  r_questions.append("instructions", CandidTypeVecText{&req.q_instructions});

  CandidTypeRecord r_options;
  r_options.append("question_id", CandidTypeVecText{&req.o_question_ids});
  r_options.append("key", CandidTypeVecText{&req.o_keys});
  r_options.append("description", CandidTypeVecText{&req.o_descriptions});

  CandidTypeRecord r_in;
  r_in.append("state", state);
  r_in.append("questions", CandidTypeVecRecord{&r_questions});
  r_in.append("options", CandidTypeVecRecord{&r_options});
  r_in.append("scope", CandidTypeOptText{&req.scope});
  ic_api.from_wire(r_in);
}

// The outcome of one step of a request: the answers so far (of this step and
// the earlier ones, from the request file), and what is still pending.
struct decision_step {
  std::string error;
  std::vector<decision_question> questions;
  std::map<std::string, decision_answer> answers;
  uint64_t input_tokens = 0;
  // laya: the work of this step, n x encoder layers per window: a pass over
  // several steps counts its tokens once
  uint64_t layer_tokens = 0;
  uint64_t windows = 0; // laya: the windows run, a head alone included
  std::vector<std::string> pending;
  kev_progress progress;
  // kev, julia-2: the tokens of the state and of the questions that were
  // pending when the step began
  uint64_t request_tokens = 0;
};

// The instruction limits of one step's message: the kev and laya guards'.
struct step_limits {
  uint64_t kev_max = KEV_INSTRUCTIONS_MAX;
  uint64_t laya_max = KEV_INSTRUCTIONS_MAX;
};

// Answers what fits one message of the pending questions of a request. The
// answers are kept in the request file, so the next step continues from it.
decision_step run_decision_step(const decision_request &req,
                                const std::string &principal_id,
                                step_limits &limits) {
  decision_step r;
  const std::string scope = req.scope.value_or("");
  if (req.scope.has_value()) {
    r.error = check_scope(scope);
    if (!r.error.empty()) return r;
  }

  // --- the loaded model
  llama_context *ctx = icpp_persisted_ctx();
  if (ctx == nullptr) {
    r.error = "no model loaded";
    return r;
  }
  decision_context &d = g_decision;
  if (d.type == COMMON_DECISION_TYPE_NONE) {
    r.error = "the loaded model is not a decision model";
    return r;
  }
  if (!d.error.empty()) {
    r.error = d.error;
    return r;
  }

  common_json state_json;
  std::vector<decision_question> &questions = r.questions;
  r.error = parse(d, req, state_json, questions);
  if (!r.error.empty()) return r;

  // --- answers of earlier calls of this request
  std::string path, pass_path, question_path, path_error;
  const std::string model_id = model_identity(llama_get_model(ctx));
  const std::string hash = request_hash(model_id, req);
  const std::string name = "decision-" + hash;
  if (!get_canister_path_session(scoped(scope, name + ".json"), principal_id,
                                 path, path_error) ||
      !get_canister_path_session(scoped(scope, name + ".pass"), principal_id,
                                 pass_path, path_error) ||
      !get_canister_path_session(
          scoped(scope, QUESTION_PREFIX + hash + ".session"), principal_id,
          question_path, path_error)) {
    r.error = path_error;
    return r;
  }
  std::map<std::string, decision_answer> &answers = r.answers;
  answers = load_answers(path);
  log_line("request: " + std::to_string(questions.size()) + " question(s), " +
           req.state_label + " state of " +
           std::to_string(req.state_label == "Json" ? req.state_json.size()
                                                    : req.state_text.size()) +
           " bytes, token budget " +
           (max_tokens_update ? std::to_string(max_tokens_update) : "none") +
           (answers.empty() ? ""
                            : ", " + std::to_string(answers.size()) +
                                  " answered by earlier calls"));

  // --- prompts of the pending questions. All are checked BEFORE any forward
  //     pass (rendering + tokenizing costs ~1/1000 of a pass), so an invalid
  //     question never discards the work of this call.
  const uint64_t budget = max_tokens_update; // 0 = no limit
  const bool kev = d.type == COMMON_DECISION_TYPE_KEV;
  const bool stores_state = d.stores_state();
  // kev: the state prefix, decoded over calls; laya: the whole prompt
  const uint64_t n_tokens_max =
      kev ? llama_n_ubatch(ctx)
          : std::min(llama_n_ubatch(ctx), llama_n_ctx(ctx));
  if (stores_state && (llama_n_seq_max(ctx) != 1 || llama_n_rs_seq(ctx) != 0)) {
    r.error = std::string("a ") + (kev ? "kev" : "Julia-2") +
              " decision model needs one sequence: load it "
              "without --parallel / --kv-unified options";
    return r;
  }
  if (d.julia2 && llama_n_batch(ctx) < KEV_STEP) {
    r.error = "a Julia-2 decision model needs a --batch-size of at least " +
              std::to_string(KEV_STEP);
    return r;
  }
  std::vector<llama_token> state_tokens; // kev, julia-2
  std::string state_text;                // julia-2
  std::vector<task> tasks;
  for (const auto &q : questions) {
    if (answers.count(q.id)) {
      continue;
    }
    task t{&q, {}, {}};
    std::string layout_error;
    if (d.julia2) {
      // no option markers: the scores are read at the last token
      std::string question_text;
      layout_error =
          split_prompt_julia2(d, state_json, q, state_text, question_text);
      if (state_tokens.empty()) {
        state_tokens = common_tokenize(d.vocab, state_text, false, true);
      }
      t.tokens = common_tokenize(d.vocab, question_text, false, true);
    } else if (kev) {
      size_t state_end = 0;
      t.tokens =
          common_tokenize(d.vocab, render(d, state_json, q), false, true);
      layout_error =
          fill_task_kev(d, t.tokens, q, t.markers, t.pointer, state_end);
      if (layout_error.empty()) {
        // the state prefix is the same for every question of the request
        const std::vector<llama_token> prefix(t.tokens.begin(),
                                              t.tokens.begin() + state_end);
        if (state_tokens.empty()) {
          state_tokens = prefix;
        } else if (prefix != state_tokens) {
          layout_error = "unexpected layout of the decision prompt";
        }
        t.tokens.erase(t.tokens.begin(), t.tokens.begin() + state_end);
        for (auto &m : t.markers) {
          m -= state_end;
        }
        t.pointer -= state_end;
      }
    } else {
      t.tokens =
          common_tokenize(d.vocab, render(d, state_json, q), false, true);
      layout_error = fill_task_laya(d, t.tokens, q, t.markers);
    }
    if (!layout_error.empty()) {
      r.error = "questions." + q.id + ": " + layout_error;
      return r;
    }
    const uint64_t n = t.tokens.size();
    if (stores_state && state_tokens.size() + n > llama_n_ctx(ctx)) {
      r.error = "questions." + q.id + ": the state (" +
                std::to_string(state_tokens.size()) +
                " tokens) and the question (" + std::to_string(n) +
                " tokens) are more than the loaded --ctx-size (" +
                std::to_string(llama_n_ctx(ctx)) + ")";
      return r;
    }
    if (d.julia2) { // its tokens are decoded over calls, as the state's
      tasks.push_back(std::move(t));
      continue;
    }
    if (n > n_tokens_max) {
      r.error = "questions." + q.id + ": the prompt has " + std::to_string(n) +
                " tokens, more than the loaded --ubatch-size / "
                "--ctx-size allow (" +
                std::to_string(n_tokens_max) + ")";
      return r;
    }
    // a laya pass can run one encoder layer per call
    if (budget > 0 &&
        n > (kev ? budget : saturating_mul(budget, d.n_layer_enc))) {
      r.error = "questions." + q.id + ": the prompt has " + std::to_string(n) +
                " tokens, more than one update call can evaluate" +
                (kev ? "" : " in one encoder layer") +
                " (max_tokens_update = " + std::to_string(budget) + ")";
      return r;
    }
    tasks.push_back(std::move(t));
  }

  if (stores_state) {
    r.request_tokens = state_tokens.size();
    for (const auto &t : tasks) {
      r.request_tokens += t.tokens.size();
    }
  }

  // --- answer the pending questions, in request order, while they fit this
  //     call's token budget; the rest is answered by the next call
  uint64_t &input_tokens = r.input_tokens;
  std::vector<std::string> &pending = r.pending;
  kev_progress &progress = r.progress;
  const std::string answer_error =
      !stores_state ? answer_laya(ctx, d, pass_path, tasks, budget,
                                  limits.laya_max, answers, pending,
                                  input_tokens, r.layer_tokens, r.windows)
      : tasks.empty()
          ? ""
          : answer_kev(ctx, d, principal_id, scope, model_id, question_path,
                       state_tokens, tasks, budget, limits.kev_max, answers,
                       pending, input_tokens, progress);
  if (!answer_error.empty()) {
    r.error = answer_error;
    return r;
  }

  // --- keep the answers for the next call, or clean up when complete
  if (pending.empty()) {
    std::error_code ec;
    std::filesystem::remove(path, ec);
  } else if (!save_answers(path, answers)) {
    r.error = "failed to save the answers so far to " + path;
    return r;
  }

  {
    std::string summary = std::to_string(input_tokens) + " tokens this call, " +
                          std::to_string(answers.size()) + "/" +
                          std::to_string(questions.size()) +
                          " questions answered";
    for (size_t i = 0; i < pending.size(); i++) {
      summary += (i ? ", " : ", pending: ") + pending[i];
    }
    log_line(summary);
  }

  return r;
}

// Replies with the outcome of a step: its error, or the answers so far.
void send_step(IC_API &ic_api, const decision_step &r) {
  if (!r.error.empty()) {
    send_error(ic_api, r.error);
    return;
  }
  send_result(ic_api, r.questions, r.answers, r.input_tokens, r.pending,
              r.progress);
}

} // namespace

// One run_decision call: answers what fits one message, and replies with the
// answers so far and what is still pending.
void run_decision() {
  IC_API ic_api(CanisterUpdate{std::string(__func__)}, false);
  if (!has_admin_update_or_whitelisted(ic_api)) {
    send_access_denied_api_error(ic_api);
    return;
  }
  decision_request req;
  decision_request_from_wire(ic_api, req);
  step_limits limits;
  send_step(ic_api,
            run_decision_step(req, ic_api.get_caller().get_text(), limits));
}

// The step loop of run_decision_full. A coroutine: each co_await is a new
// message.
static IC_Async run_decision_full_async() {
  IC_API ic_api(CanisterUpdate{"run_decision_full"}, false);
  if (!has_admin_update_or_whitelisted(ic_api)) {
    send_access_denied_api_error(ic_api);
    co_return;
  }
  decision_request req;
  decision_request_from_wire(ic_api, req);
  const std::string principal_id = ic_api.get_caller().get_text();
  // Keeps the model from changing while this call is suspended between steps.
  // Answers need no lock: each step reloads them, and they are deterministic.
  static uint64_t n_calls = 0;
  SessionBusy busy{"run_decision_full#" + std::to_string(++n_calls)};

  step_limits limits;
  uint64_t input_tokens = 0;
  uint64_t layer_tokens = 0;
  uint32_t steps = 0;
  uint64_t max_tokens = 0; // kev, julia-2: see below
  decision_step r;
  while (true) {
    const uint64_t i0 = instruction_counter();
    r = run_decision_step(req, principal_id, limits);
    ++steps;
    input_tokens += r.input_tokens;
    layer_tokens += r.layer_tokens;
    log_line("full: step " + std::to_string(steps) + ", " +
             std::to_string(r.input_tokens) + " tokens, " +
             std::to_string(r.pending.size()) + " pending, " +
             billions(instruction_counter() - i0) + " instructions");
    if (!r.error.empty() || r.pending.empty()) break;
    if (r.input_tokens == 0 && r.windows == 0) {
      // Nothing fits the message of a step after a yield: a single forward
      // pass of this model and question is too large for it.
      r.error = "run_decision_full: question " + r.pending.front() +
                " needs more instructions than a step after a yield has; "
                "answer it with run_decision";
      break;
    }
    // Calls running side by side can evict each other's stored state or
    // question over and over, when more of them run than the caps allow. This
    // call then stops after twice the tokens it needs, with the rest pending.
    if (steps == 1) max_tokens = 2 * r.request_tokens;
    if (max_tokens > 0 && input_tokens >= max_tokens) {
      log_line("full: stopped after " + std::to_string(input_tokens) +
               " tokens, twice what the request needs: other calls keep "
               "removing its stored state or question");
      break;
    }
    // Commit this step and continue in a new message. On an error (the
    // canister is stopping, or the yield was not performed), reply with the
    // answers so far: the rest is pending.
    IC_CallResult<void> y = co_await ic_api.yield_fresh_budget();
    if (!y) {
      log_line("full: yield failed: " + y.error().to_string());
      break;
    }
    limits.kev_max = DECISION_CALLBACK_INSTRUCTIONS;
    limits.laya_max = DECISION_CALLBACK_INSTRUCTIONS;
    busy.touch();
  }
  // laya: a pass over several steps counts its tokens once
  if (layer_tokens > 0) {
    const uint64_t n_layer = g_decision.n_layer_enc;
    input_tokens = (layer_tokens + n_layer - 1) / n_layer;
  }
  r.input_tokens = input_tokens;
  send_step(ic_api, r);
}

// One update call that answers the whole request, yielding to itself between
// steps.
void run_decision_full() { run_decision_full_async(); }

//
// stored states: pins, and removing a scope
//

namespace {

std::string pin_path(const std::string &state_path) {
  return state_path + ".pin";
}

void send_status_ok(IC_API &ic_api) {
  CandidTypeRecord r;
  r.append("status_code", CandidTypeNat16{Http::StatusCode::OK});
  ic_api.to_wire(CandidTypeVariant{"Ok", r});
}

// The caller's directory of `scope`, after checking the scope. With
// `allow_none`, "" is the caller's sessions/ directory itself: the states of
// requests without a scope (never for remove_decision_scope, which would
// otherwise empty it).
bool scope_dir(IC_API &ic_api, const std::string &scope, std::string &dir,
               bool allow_none = false) {
  const std::string error =
      allow_none && scope.empty() ? "" : check_scope(scope);
  if (!error.empty()) {
    send_error(ic_api, error);
    return false;
  }
  dir = ".canister_cache/" + ic_api.get_caller().get_text() + "/sessions" +
        (scope.empty() ? "" : "/" + scope);
  return true;
}

} // namespace

bool decision_state_pinned(const std::string &file, uint64_t now_ns) {
  // the state of a stamp or pin file is the state itself
  std::string state = file;
  for (const std::string suffix : {".icppfmt", ".pin"}) {
    if (string_ends_with(state, suffix)) {
      state.resize(state.size() - suffix.size());
      break;
    }
  }
  if (!is_state_file(state)) {
    return false;
  }
  std::ifstream in(pin_path(state));
  uint64_t until_ns = 0;
  return bool(in >> until_ns) && until_ns > now_ns;
}

void remove_decision_state(const std::string &state_path) {
  std::error_code ec;
  std::filesystem::remove(state_path, ec);
  std::filesystem::remove(pin_path(state_path), ec);
  prompt_cache_remove_stamp(state_path);
}

void remove_decision_scope() {
  IC_API ic_api(CanisterUpdate{std::string(__func__)}, false);
  if (!has_admin_update_or_whitelisted(ic_api)) {
    send_access_denied_api_error(ic_api);
    return;
  }
  std::string scope;
  ic_api.from_wire(CandidTypeText{&scope});
  std::string dir;
  if (!scope_dir(ic_api, scope, dir)) {
    return;
  }

  // std::filesystem::remove_all does not work in a canister: remove the
  // files one by one (listed first, not while iterating), then the directory
  namespace fs = std::filesystem;
  std::vector<fs::path> files;
  std::error_code ec;
  for (fs::directory_iterator it(dir, ec), end; !ec && it != end;
       it.increment(ec)) {
    files.push_back(it->path());
  }
  for (const auto &f : files) {
    std::error_code ec_rm;
    fs::remove(f, ec_rm);
  }
  std::error_code ec_dir;
  fs::remove(dir, ec_dir);
  log_line("scope: removed " + dir + " (" + std::to_string(files.size()) +
           " files)");
  send_status_ok(ic_api);
}

void pin_decision_state() {
  IC_API ic_api(CanisterUpdate{std::string(__func__)}, false);
  if (!has_admin_update_or_whitelisted(ic_api)) {
    send_access_denied_api_error(ic_api);
    return;
  }
  std::string scope, state_key;
  uint64_t until_ns = 0;
  CandidTypeRecord r_in;
  r_in.append("scope", CandidTypeText{&scope});
  r_in.append("state_key", CandidTypeText{&state_key});
  r_in.append("until_ns", CandidTypeNat64{&until_ns});
  ic_api.from_wire(r_in);

  std::string dir;
  if (!scope_dir(ic_api, scope, dir, true)) {
    return;
  }
  const std::string key_error = check_state_key(state_key);
  if (!key_error.empty()) {
    send_error(ic_api, key_error);
    return;
  }
  const std::string state = dir + "/" + STATE_PREFIX + state_key + ".session";
  std::error_code ec;
  if (!std::filesystem::exists(state, ec)) {
    send_error(ic_api, "no stored state " + state_key +
                           (scope.empty() ? "" : " in scope " + scope));
    return;
  }
  std::ofstream out(pin_path(state), std::ios::trunc);
  out << until_ns;
  if (!out) {
    send_error(ic_api, "failed to pin " + state);
    return;
  }
  log_line("state: pinned " + state + " until " + std::to_string(until_ns));
  send_status_ok(ic_api);
}

void unpin_decision_state() {
  IC_API ic_api(CanisterUpdate{std::string(__func__)}, false);
  if (!has_admin_update_or_whitelisted(ic_api)) {
    send_access_denied_api_error(ic_api);
    return;
  }
  std::string scope, state_key;
  CandidTypeRecord r_in;
  r_in.append("scope", CandidTypeText{&scope});
  r_in.append("state_key", CandidTypeText{&state_key});
  ic_api.from_wire(r_in);

  std::string dir;
  if (!scope_dir(ic_api, scope, dir, true)) {
    return;
  }
  const std::string key_error = check_state_key(state_key);
  if (!key_error.empty()) {
    send_error(ic_api, key_error);
    return;
  }
  const std::string state = dir + "/" + STATE_PREFIX + state_key + ".session";
  std::error_code ec;
  if (std::filesystem::remove(pin_path(state), ec)) {
    log_line("state: unpinned " + state);
  }
  send_status_ok(ic_api);
}
