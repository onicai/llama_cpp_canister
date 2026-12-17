#include "utils.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdio.h>
#include <string>

#include "auth.h"
#include "http.h"
#include "ic_api.h"

// NOTE the path: a bare #include "unicode.h" resolves to the TOKENIZER's header,
// because cpp_include_dirs lists .../fork/src before .../fork/common.
#include "common/unicode.h"
// "common/" prefix: a bare "common.h" resolves to ggml/src/ggml-cpu/common.h
#include "common/arg.h"
#include "common/common.h"

#include <map>

bool open_ifstream(const std::string &filename,
                   const std::ios_base::openmode &mode,
                   std::ifstream &if_stream, std::string &msg) {
  if_stream.open(filename.c_str(), mode);
  if (!if_stream.is_open()) {
    msg = "ERROR: failed to open ifstream for file " + filename;
    return false;
  }
  return true;
}

bool open_ofstream(const std::string &filename,
                   const std::ios_base::openmode &mode,
                   std::ofstream &of_stream, std::string &msg) {
  of_stream.open(filename.c_str(), mode);
  if (!of_stream.is_open()) {
    msg = "ERROR: failed to open ofstream for file " + filename;
    return false;
  }
  return true;
}

std::tuple<int, std::vector<char *>, std::unique_ptr<std::vector<std::string>>>
get_args_for_main(IC_API &ic_api) {
  // Use unique_ptr to ensure the lifetime of args
  auto args = std::make_unique<std::vector<std::string>>();
  CandidTypeRecord r_in;
  r_in.append("args", CandidTypeVecText{args.get()});
  ic_api.from_wire(r_in);

  // The first argv is always the program name
  args->insert(args->begin(), "llama_cpp_canister");

  // Construct argc
  int argc = args->size();

  // Construct argv
  std::vector<char *> argv(argc);
  for (int i = 0; i < argc; ++i) {
    argv[i] = &(*args)[i][0]; // Convert std::string to char*
  }

  // Print argc and argv
  // std::cout << "llama_cpp: " << std::string(__func__) << " - " << "argc: " << argc << std::endl;
  // for (int i = 0; i < argc; ++i) {
  //   std::cout << "llama_cpp: " << std::string(__func__) << " - " << "argv[" << i << "] = " << argv[i] << std::endl;
  // }

  return std::make_tuple(argc, std::move(argv), std::move(args));
}

// The first option in the args that needs an admin, or "": --log-disable, and
// any option that names a file or a model. Walks the args as
// common_params_parse_ex does, with llama.cpp's own option table, whose value
// hints say what an option names (FNAME, JINJA_TEMPLATE_FILE, MODEL_URL,
// <user>/<model>, ...).
static std::string find_admin_option(int argc, char **argv) {
  common_params params;
  const common_params_context ctx =
      common_params_parser_init(params, LLAMA_EXAMPLE_COMPLETION);
  std::map<std::string, const common_arg *> options;
  for (const auto &opt : ctx.options) {
    for (const char *name : opt.args)
      options[name] = &opt;
    for (const char *name : opt.args_neg)
      options[name] = &opt;
  }

  for (int i = 1; i < argc; ++i) {
    std::string name = argv[i];
    if (name.starts_with("--"))
      std::replace(name.begin(), name.end(), '_', '-');
    const auto it = options.find(name);
    if (it == options.end()) return ""; // the parser stops here with an error
    const common_arg &opt = *it->second;

    if (name == "--log-disable") return name;
    const std::string hint = opt.value_hint ? opt.value_hint : "";
    for (const char *file_hint :
         {"FNAME", "FILE", "PATH", "DIR", "MODEL_URL", "<model>"}) {
      if (hint.find(file_hint) != std::string::npos && name != "--prompt-cache")
        return name;
    }
    if (opt.handler_void || opt.handler_bool) continue;
    i += opt.handler_str_str ? 2 : 1;
  }
  return "";
}

bool reject_admin_options(IC_API &ic_api, int argc, char **argv) {
  if (has_admin_update_role(ic_api)) return false;
  const std::string option = find_admin_option(argc, argv);
  if (option.empty()) return false;
  send_output_record_result_error_to_wire(
      ic_api, Http::StatusCode::Unauthorized,
      "Access Denied: " + option +
          " needs a controller or the AdminUpdate role.");
  return true;
}

bool take_embedding_args(int &argc, char **argv, EmbeddingArgs &out,
                         std::string &error) {
  bool pooling_rank = false;
  int kept = 0;
  for (int i = 0; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--embedding" || arg == "--embeddings") {
      out.classifier = true;
      continue;
    }
    if (arg == "--pooling") {
      pooling_rank = i + 1 < argc && std::string(argv[++i]) == "rank";
      if (!pooling_rank) {
        error = "--pooling: only rank is supported, with --embedding";
        return false;
      }
      continue;
    }
    argv[kept++] = argv[i];
  }
  argc = kept;
  // Only a sequence classifier is served (run_classify): an embeddings context
  // of any other kind has no endpoint, and cannot generate either
  if (out.classifier != pooling_rank) {
    error = "--embedding and --pooling rank go together: they load a sequence "
            "classifier for run_classify";
    return false;
  }
  return true;
}

void apply_embedding_args(const EmbeddingArgs &args, common_params &params) {
  if (args.classifier) {
    params.embedding = true;
    params.pooling_type = LLAMA_POOLING_TYPE_RANK;
  }
}

bool my_create_directory(const std::filesystem::path &dir_path,
                         std::string &error_msg) {
  if (!dir_path.empty() && !std::filesystem::exists(dir_path)) {
    std::error_code ec;
    std::filesystem::create_directories(
        dir_path, ec); // Use the non-exception-throwing version
    if (ec) {
      error_msg = ec.message();
      return false;
    }
  }
  return true;
}

void send_output_record_result_error_to_wire(IC_API &ic_api,
                                             uint16_t http_status_code,
                                             const std::string &error_msg) {
  CandidTypeRecord r_out;
  r_out.append("status_code", CandidTypeNat16{http_status_code});
  r_out.append("conversation", CandidTypeText{""});
  r_out.append("output", CandidTypeText{""});
  r_out.append("error", CandidTypeText{error_msg});
  r_out.append("prompt_remaining", CandidTypeText{""});
  r_out.append("generated_eog", CandidTypeBool{false});
  ic_api.to_wire(CandidTypeVariant{"Err", r_out});
}

// U+FFFD REPLACEMENT CHARACTER, written out as bytes. Deliberately not built via
// common_unicode_cpt_to_utf8(), which throws (and a throw traps here).
static const char *const UTF8_REPLACEMENT = "\xEF\xBF\xBD";

size_t utf8_valid_prefix_len(const std::string &s, bool *clean) {
  size_t i = 0;
  while (i < s.size()) {
    const utf8_parse_result r = common_parse_utf8_codepoint(s, i);
    if (r.status == utf8_parse_result::INCOMPLETE) {
      // Ran out of input mid-sequence. By definition this can only happen at the
      // end, so `i` is the split point.
      break;
    }
    if (r.status == utf8_parse_result::INVALID) {
      // A genuinely bad byte, not a chunk boundary. Step over it so we never
      // stall carrying a byte that will never complete; utf8_sanitize() replaces
      // it before the prefix goes on the wire.
      if (clean != nullptr) {
        *clean = false;
      }
      i += 1;
      continue;
    }
    i += r.bytes_consumed;
  }
  return i;
}

std::string utf8_sanitize(std::string s) {
  // Fast path: one scan, and if there is nothing to replace hand the string
  // back untouched. Model output is valid UTF-8 on all but the rare split, so
  // this skips building a second buffer on essentially every call.
  bool clean = true;
  if (utf8_valid_prefix_len(s, &clean) == s.size() && clean) {
    return s; // a by-value parameter is moved, not copied, on return
  }

  std::string out;
  out.reserve(s.size());
  size_t i = 0;
  while (i < s.size()) {
    const utf8_parse_result r = common_parse_utf8_codepoint(s, i);
    if (r.status == utf8_parse_result::SUCCESS) {
      out.append(s, i, r.bytes_consumed);
      i += r.bytes_consumed;
    } else if (r.status == utf8_parse_result::INVALID) {
      out += UTF8_REPLACEMENT;
      i += 1;
    } else {
      // INCOMPLETE: a truncated tail with nothing left to read.
      out += UTF8_REPLACEMENT;
      break;
    }
  }
  return out;
}

std::string utf8_session_key(const std::string &path_prompt_cache,
                             const std::string &principal_id) {
  std::string p = path_prompt_cache;
  const size_t pos = p.find_first_not_of('/');
  if (pos == std::string::npos) {
    p.clear(); // empty, or nothing but slashes
  } else {
    p.erase(0, pos);
  }
  if (p.empty()) {
    return "";
  }
  return principal_id + "/" + p;
}

// See utils.h for why this is exempt from reset_static_memory().
static std::map<std::string, std::string> g_utf8_tail_carry;

std::string utf8_carry_get(const std::string &session_key) {
  auto it = g_utf8_tail_carry.find(session_key);
  return it == g_utf8_tail_carry.end() ? std::string() : it->second;
}

void utf8_carry_set(const std::string &session_key, const std::string &tail) {
  if (tail.empty()) {
    g_utf8_tail_carry.erase(session_key);
  } else {
    g_utf8_tail_carry[session_key] = tail;
  }
}

void utf8_carry_clear(const std::string &session_key) {
  g_utf8_tail_carry.erase(session_key);
}
