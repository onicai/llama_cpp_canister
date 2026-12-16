// ICPP-PATCH-START
// Internet Computer SmartContract version of: tools/completion/completion.cpp
// See: https://github.com/onicai/llama_cpp_onicai_fork/tree/master/tools/completion/README.md
#include "main_.h"
#include "classify.h"
#include "decision.h"
#include "ic_api.h"
#include "promptcache.h"
#include "ready.h"
#include "utils.h"
// ICPP-PATCH-END

// ICPP-PATCH-START
// common/chat*.cpp, common/jinja/*, common/json-schema-to-grammar.cpp and
// common/console.cpp are NOT compiled into the canister (they blow through
// ICP's WASM globals limit - see icpp.toml). The stubs in wasi-chat-stubs.cpp
// trap when called, so every chat-template code path must stay compiled out.
// Conversation mode is not supported in a canister anyway.
#define LLAMA_ICP_NO_CHAT_TEMPLATES
// ICPP-PATCH-END

#include "arg.h"
#ifndef LLAMA_ICP_NO_CHAT_TEMPLATES
#include "chat.h"
#endif
#include "common.h"
#include "console.h"
#include "llama.h"
#include "log.h"
#include "sampling.h"

#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <format>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#if defined(__unix__) || (defined(__APPLE__) && defined(__MACH__))
#include <signal.h>
#include <unistd.h>
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <signal.h>
#include <windows.h>
#endif

#if defined(_MSC_VER)
#pragma warning(disable : 4244 4267) // possible loss of data
#endif

#ifndef LLAMA_ICP_NO_CHAT_TEMPLATES
static const char *DEFAULT_SYSTEM_MESSAGE = "You are a helpful assistant";
#endif

static llama_context **g_ctx = nullptr;
// static llama_model             ** g_model; // Make this a global variable, accessible from common.cpp
llama_model **g_model = nullptr;
static common_sampler **g_smpl = nullptr;
static common_params *g_params = nullptr;

// ICPP-PATCH-START
// The checks of common_sampler_init (common/sampling.cpp) that throw, for the
// arguments that reach it: the parser already rejects non-finite penalties and
// --ignore-eos with a grammar. A malformed grammar still traps, because the
// grammar parser itself throws. Returns upstream's message, or "" when the
// arguments are fine.
static std::string sampling_args_error(const llama_model *model,
                                       const common_params_sampling &sparams) {
  const std::string &grammar = common_grammar_value(sparams.grammar);
  if (grammar.empty()) return "";
  const llama_vocab *vocab = llama_model_get_vocab(model);
  for (const auto &b : sparams.logit_bias) {
    if (b.bias == -INFINITY && llama_vocab_is_eog(vocab, b.token)) {
      return "EOG tokens cannot be banned when a grammar is set";
    }
  }
#ifndef LLAMA_USE_LLGUIDANCE
  if (grammar.compare(0, 11, "%llguidance") == 0) {
    return "failed to parse grammar: llguidance is not enabled";
  }
#endif
  // A grammar that parses but is rejected, e.g. for left recursion: the init
  // returns null and common_sampler_init throws "failed to parse grammar".
  if (!sparams.grammar_lazy) {
    llama_sampler *g =
        llama_sampler_init_grammar(vocab, grammar.c_str(), "root");
    if (!g) return "failed to parse grammar";
    llama_sampler_free(g);
  }
  return "";
}
// ICPP-PATCH-END
static std::vector<llama_token> *g_input_tokens = nullptr;
static std::ostringstream *g_output_ss = nullptr;
static std::vector<llama_token> *g_output_tokens = nullptr;
static bool is_interacting = false;
static bool need_insert_eot = false;

// ICPP-PATCH-START
// The model & context must survive across canister update calls (Orthogonal
// Persistence). Upstream's common_init_result owns both, so we keep the owning
// pointer alive in static memory instead of release()-ing the model out of it.
// They are freed together in icpp_free_model().
static common_init_result_ptr g_llama_init;
static llama_model *g_model_persistent = nullptr;
static llama_context *g_ctx_persistent = nullptr;

// The ggml backend owns the quantization tables that the persisted model
// references, so llama_backend_free() must NOT be called at the end of main_().
// It is called from icpp_free_model(), together with freeing the model.
static bool g_backend_initialized = false;
// ICPP-PATCH-END

static void print_usage(int argc, char **argv) {
  (void)argc;

  LOG("\nexample usage:\n");
  LOG("\n  text generation:     %s -m your_model.gguf -p \"I believe the meaning of life is\" -n 128\n",
      argv[0]);
  LOG("\n  chat (conversation): %s -m your_model.gguf -p \"You are a helpful assistant\" -cnv\n",
      argv[0]);
  LOG("\n");
}

static bool file_exists(const std::string &path) {
  std::ifstream f(path.c_str());
  return f.good();
}

static bool file_is_empty(const std::string &path) {
  std::ifstream f;
  f.exceptions(std::ifstream::failbit | std::ifstream::badbit);
  f.open(path.c_str(), std::ios::in | std::ios::binary | std::ios::ate);
  return f.tellg() == 0;
}

//icpp-start NO CONSOLE
// #if defined (__unix__) || (defined (__APPLE__) && defined (__MACH__)) || defined (_WIN32)
// static void sigint_handler(int signo) {
//     if (signo == SIGINT) {
//         if (!is_interacting && g_params->interactive) {
//             is_interacting  = true;
//             need_insert_eot = true;
//         } else {
//             console::cleanup();
//             LOG("\n");
//             common_perf_print(*g_ctx, *g_smpl);
//
//             // make sure all logs are flushed
//             LOG("Interrupted by user\n");
//             common_log_pause(common_log_main());
//
//             _exit(130);
//         }
//     }
// }
// #endif
//icpp-end NO CONSOLE

// With max_instructions > 0, a call stops decoding before it would exceed it.
// ICPP_SAVE_RESERVE: room to save the session file (measured: at most 0.32B).
// g_decode_rate: the instructions per token measured by the last call on the
// loaded model, assumed until this call measured its own. Before any call
// measured it, a call first decodes 1 token alone to measure it: the larger
// models spend 5-9B per token, so no assumed rate is safe for all of them.
const uint64_t ICPP_SAVE_RESERVE = 1'000'000'000ULL;
static double g_decode_rate = 0.0;

// llama-cli's main, run for one chunk (see main_.h).
int main_(int argc, char **argv, std::string principal_id, bool load_model_only,
          std::string &icpp_error_msg, std::ostringstream &conversation_ss,
          std::ostringstream &output_ss, const uint64_t &max_tokens,
          std::string &prompt_remaining, bool &generated_eog,
          uint64_t &n_prompt_tokens, uint64_t &n_prompt_tokens_cached,
          uint64_t &n_prompt_tokens_decoded, uint64_t &n_tokens_generated,
          uint64_t &n_prompt_tokens_remaining, uint64_t max_instructions,
          bool *n_predict_reached) {
  // Exact token accounting (put on the wire by run.cpp). Initialize to 0 so the
  // early return-sites below (embedding tool, load_model_only) report 0; the real
  // values are assigned just before the success `return 0;` at the end.
  n_prompt_tokens = 0;
  n_prompt_tokens_cached = 0;
  n_prompt_tokens_decoded = 0;
  n_tokens_generated = 0;
  n_prompt_tokens_remaining = 0;
  LOG_INF("%s: Called with following arguments:\n", __func__);
  LOG_INF("- principal_id    = %s\n", principal_id.c_str());
  LOG_INF("- load_model_only = %s\n",
          std::format("{}", load_model_only).c_str());
  LOG_INF("- max_tokens      = %s\n", std::format("{}", max_tokens).c_str());

  common_params params;

  g_params = &params;

  // ICPP-PATCH-START
  // Per-call teardown that runs on EVERY exit from main_. The early returns
  // below used to skip the inline teardown entirely, leaking the sampler on
  // every failed call and leaving the static g_* pointers dangling into this
  // stack frame until the next call reassigned them.
  //
  // No threadpool here: since llama.cpp #27026, common_init_from_params creates the
  // threadpool at load_model and attaches it to the context, and
  // common_init_result owns it (freed after the context). It lives exactly as
  // long as the persisted context, so nothing per-call can dangle. The old
  // per-call create/attach/detach/free was the root cause of the IC0502
  // "heap out of bounds" traps; see README-0003-305ba519-IC0502.md.
  common_sampler *smpl = nullptr; // declared here so the guard can hold it
  struct CallTeardown {
    common_sampler **smpl;
    ~CallTeardown() {
      if (*smpl) {
        common_sampler_free(*smpl);
        *smpl = nullptr;
      }
      // Close the log file and reset pointers, so the next call starts fresh
      common_log_set_file(common_log_main(), nullptr);
      reset_static_memory();
    }
  } teardown{&smpl};

  // Instructions per phase of this call, for the canister log (0 natively).
  uint64_t ins_clear = 0, ins_load = 0, ins_decode = 0, ins_save = 0;
  // The highest instructions per decoded token seen in this call, used to
  // stay within max_instructions. The guard is off natively, where the
  // instruction counter is 0.
  double decode_rate = 0.0;
  bool instructions_exhausted = false;
  const bool instructions_guard =
      max_instructions > 0 && instruction_counter() > 0;
  // --embedding and --pooling, as llama-server takes them (see utils.h)
  EmbeddingArgs embedding_args;
  if (!take_embedding_args(argc, argv, embedding_args, icpp_error_msg)) {
    return 1;
  }
  // --decision-pass-store (see decision.h)
  decision_pass_store pass_store = decision_pass_store::file;
  if (!take_decision_args(argc, argv, pass_store, icpp_error_msg)) {
    return 1;
  }
  // ICPP-PATCH-END

  if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMPLETION,
                           print_usage)) {
    // ICPP-PATCH-START
    icpp_error_msg = "Error in common_params_parse.";
    // ICPP-PATCH-END
    return 1;
  }

  // ICPP-PATCH-START
  apply_embedding_args(embedding_args, params);

  // A canister is single threaded. Constructing a std::thread traps at runtime
  // in this build, so clamp the thread counts right after parsing the CLI args.
  params.cpuparams.n_threads = 1;
  params.cpuparams_batch.n_threads = 1;

  // b10076 defaults params.use_jinja to true (common.h), but common/jinja/* and
  // common/chat*.cpp are not compiled into the canister (WASM globals limit) --
  // src/wasi-chat-stubs.cpp traps if a template path is actually taken. Force it
  // off so every downstream use_jinja branch is consistent with what is linked.
  //
  // This also keeps tokenization identical to b4531: upstream computes
  //   add_bos = llama_vocab_get_add_bos(vocab) && !params.use_jinja
  // which would silently flip add_bos to false and change tokenization.
  params.use_jinja = false;

  // A canister has no network. Force offline so the model-resolution path in
  // common_params_handle_model (arg.cpp) skips common_download_run_tasks
  // entirely. Models are uploaded into the virtual filesystem, never fetched.
  params.offline = true;
  // ICPP-PATCH-END

  common_init();

  auto &sparams = params.sampling;

  // save choice to use color for later
  // (note for later: this is a slightly awkward choice)
  //icpp-patch console::init(params.simple_io, params.use_color);
  //icpp-patch atexit([]() { console::cleanup(); });

  // Note: upstream removed params.logits_all (and with it the 'please use the
  //       perplexity tool' guard), so there is nothing to check here anymore.

  // ICPP-PATCH: load_model loads an embedding model (a sequence classifier,
  // served by run_classify); only generation is refused, with an error.
  if (params.embedding && !load_model_only) {
    icpp_error_msg = "--embedding is for load_model only: an embedding model "
                     "has no text generation.";
    return 1;
  }

  if (params.n_ctx != 0 && params.n_ctx < 8) {
    LOG_WRN("%s: warning: minimum context size is 8, using minimum size.\n",
            __func__);
    params.n_ctx = 8;
  }

  if (params.rope_freq_base != 0.0) {
    LOG_WRN("%s: warning: changing RoPE frequency base to %g.\n", __func__,
            params.rope_freq_base);
  }

  if (params.rope_freq_scale != 0.0) {
    LOG_WRN("%s: warning: scaling RoPE frequency by %g.\n", __func__,
            params.rope_freq_scale);
  }

  // ICPP-PATCH-START
  // Initialize the backend only once. It must stay alive for as long as the
  // persisted model exists (llama_backend_free is called by icpp_free_model).
  if (!g_backend_initialized) {
    LOG_INF("%s: llama backend init\n", __func__);

    llama_backend_init();
    llama_numa_init(params.numa);

    g_backend_initialized = true;
  }
  // ICPP-PATCH-END

  // ICPP-PATCH: model & context live in static memory, to preserve across calls
  llama_model *&model = g_model_persistent;
  llama_context *&ctx = g_ctx_persistent;

  // ICPP-PATCH-START
  // Don't give error if embd_inp = session_tokens. All is OK to just keep going
  bool embd_inp_is_session_tokens = false;

  // Keep track of the prompt portion not yet processed
  prompt_remaining.clear();

  g_model = &model;
  g_ctx = &ctx;
  g_smpl = &smpl;
  // ICPP-PATCH-END

#ifndef LLAMA_ICP_NO_CHAT_TEMPLATES
  std::vector<common_chat_msg> chat_msgs;
#endif

  // load the model and apply lora adapter, if any
  LOG_INF("%s: load the model and apply lora adapter, if any\n", __func__);

  // ICPP-PATCH-START
  // Load the model & context only once and keep them alive in Orthogonal
  // Persisted memory. Ownership stays with the static g_llama_init, so that
  // icpp_free_model() can release model + context together.
  // Key the reuse decision on BOTH pointers: common_init_from_params can
  // return a loaded model with a NULL context (e.g. bad context params), and
  // keying on the model alone would then skip this load branch forever --
  // every later call fails at the ctx null-check with no way to recover.
  if (model == nullptr || ctx == nullptr) {
    if (model != nullptr || ctx != nullptr) {
      // Half-initialized persisted state from a failed earlier load: free it
      // BEFORE the new load, so two models never coexist in the heap.
      // icpp_free_model() also frees the backend (the guard above already
      // ran this call), so re-init it for the load below.
      icpp_free_model();
      llama_backend_init();
      llama_numa_init(params.numa);
      g_backend_initialized = true;
    }
    // ICPP-PATCH-START
    // common_init_from_params also builds samplers from params.sampling, and
    // common_sampler_init throws on a rejected grammar, which traps. The
    // canister does not use those samplers (it creates its own for each call,
    // after sampling_args_error has checked the arguments), except with
    // --backend-sampling, where the context keeps them. So load without the
    // grammar, and put it back for the check.
    common_grammar grammar_at_load;
    const bool hold_grammar = !params.sampling.backend_sampling;
    if (hold_grammar) std::swap(grammar_at_load, params.sampling.grammar);
    g_llama_init = common_init_from_params(params);
    if (hold_grammar) std::swap(grammar_at_load, params.sampling.grammar);
    // ICPP-PATCH-END

    if (!g_llama_init) {
      LOG_ERR("%s: error: common_init_from_params returned null\n", __func__);
      icpp_error_msg = std::format(
          "{}: error: common_init_from_params returned null)", __func__);
      return 1;
    }

    model = g_llama_init->model();
    ctx = g_llama_init->context();

    // ICPP-PATCH: set up (or clear) the decision model state for EVERY load
    // path: load_model, and run_update/run_query with --model.
    if (model) decision_init(model, ctx, pass_store);
  } else {
    LOG_INF("%s: reusing the model & context loaded in a previous call\n",
            __func__);
  }
  // ICPP-PATCH-END

  if (model == NULL) {
    LOG_ERR("%s: error: unable to load model\n", __func__);
    // ICPP-PATCH-START
    icpp_error_msg = std::format("{}: error: unable to load model)", __func__);
    // ICPP-PATCH-END
    return 1;
  }

  if (ctx == NULL) {
    LOG_ERR("%s: error: unable to create context\n", __func__);
    // ICPP-PATCH-START
    icpp_error_msg =
        std::format("{}: error: unable to create context)", __func__);
    // ICPP-PATCH-END
    return 1;
  }

  // ICPP-PATCH-START
  // A decision model has no text generation: it is served by run_decision.
  // run.cpp rejects this up front when one is already loaded; this catches a
  // decision model loaded by this very call (--model in run_update args).
  if (!load_model_only && decision_model_loaded()) {
    icpp_error_msg = "The loaded model is a decision model: use run_decision.";
    return 1;
  }
  if (!load_model_only && classify_model_loaded()) {
    icpp_error_msg = "The loaded model is a sequence classifier: use run_classify.";
    return 1;
  }
  // ICPP-PATCH-END

  // ICPP-PATCH-START

  // --embedding --pooling rank loads a sequence classifier: a model without a
  // classification head would leave an embeddings context that nothing serves.
  // (Not params.embedding: llama.cpp also sets that for a decision model.)
  if (load_model_only && embedding_args.classifier && !classify_model_loaded()) {
    icpp_free_model();
    icpp_error_msg = "--embedding --pooling rank needs a sequence classifier: "
                     "this model has no classification head with labels.";
    return 1;
  }

  // Return if we are asked to ONLY load the model
  if (load_model_only) {
    return 0;
  }

  // The context is reused across calls, so we must start each inference call
  // from a clean memory. When a prompt-cache is used, the KV cache is restored
  // from the session file further down (llama_state_load_file).
  llama_memory_t mem = llama_get_memory(ctx);
  const uint64_t ins_clear_0 = instruction_counter();
  llama_memory_clear(mem, true);
  ins_clear = instruction_counter() - ins_clear_0;
  // ICPP-PATCH-END

  const llama_vocab *vocab = llama_model_get_vocab(model);

#ifndef LLAMA_ICP_NO_CHAT_TEMPLATES
  // note: the time for chat template initialization is not negligible:
  auto chat_templates = common_chat_templates_init(model, params.chat_template);
#endif

  // ICPP-PATCH-START
  // Upstream moved threadpool creation into common_init_from_params (see the
  // CallTeardown comment above), so the per-call threadpool block is gone.
  // set_process_priority is a no-op on WASI (fork common.cpp ICPP-PATCH).
  // ICPP-PATCH-END

  const int n_ctx_train = llama_model_n_ctx_train(model);
  const int n_ctx = llama_n_ctx(ctx);

  // ICPP-PATCH-START
  // The llama_context is Orthogonally Persisted and was created by load_model
  // with ITS --batch-size. A run_update/run_query call does not repeat that
  // flag, so `params.n_batch` here is common_params' 2048 default, not the
  // batch the context actually has. Sizing a decode from params.n_batch is
  // therefore wrong: the decode requires `n_tokens_all <= cparams.n_batch`
  // (llama-context.cpp). Up to b11476 that was a GGML_ASSERT, which trapped
  // the canister (IC0502 'unreachable') and left the caller's prompt-cache
  // file half-written; since b13298 the decode returns -1, and the call fails.
  // Always size batches from the context, which is the value the decode
  // checks against. Same for n_ubatch, used by the non-causal assert.
  const int n_batch_ctx = (int)llama_n_batch(ctx);
  const int n_ubatch_ctx = (int)llama_n_ubatch(ctx);
  LOG_INF("%s: context batch sizes: n_batch = %d, n_ubatch = %d\n", __func__,
          n_batch_ctx, n_ubatch_ctx);
  // ICPP-PATCH-END

  if (n_ctx > n_ctx_train) {
    LOG_WRN("%s: model was trained on only %d context tokens (%d specified)\n",
            __func__, n_ctx_train, n_ctx);
  }

#ifndef LLAMA_ICP_NO_CHAT_TEMPLATES
  // auto enable conversation mode if chat template is available
  const bool has_chat_template =
      common_chat_templates_was_explicit(chat_templates.get());
  if (params.conversation_mode == COMMON_CONVERSATION_MODE_AUTO) {
    if (has_chat_template) {
      // ICPP-PATCH-START
      // conversation mode is not supported in a canister. Do not turn it on by default.
      // LOG_INF("%s: chat template is available, enabling conversation mode (disable it with -no-cnv)\n", __func__);
      // params.conversation_mode = COMMON_CONVERSATION_MODE_ENABLED;
      LOG_INF(
          "%s: chat template is available, but since canisters do not support conversation mode, we use -no-cnv by default.)\n",
          __func__);
      params.conversation_mode = COMMON_CONVERSATION_MODE_DISABLED;
      // ICPP-PATCH-END
    } else {
      params.conversation_mode = COMMON_CONVERSATION_MODE_DISABLED;
    }
  }

  // in case user force-activate conversation mode (via -cnv) without proper chat template, we show a warning
  if (params.conversation_mode && !has_chat_template) {
    LOG_WRN(
        "%s: chat template is not available or is not supported. This may cause the model to output suboptimal responses\n",
        __func__);
  }

  // print chat template example in conversation mode
  if (params.conversation_mode) {
    if (params.enable_chat_template) {
      LOG_INF("%s: chat template example:\n%s\n", __func__,
              common_chat_format_example(chat_templates.get(), params.use_jinja,
                                         params.default_template_kwargs)
                  .c_str());
    } else {
      LOG_INF(
          "%s: in-suffix/prefix is specified, chat template will be disabled\n",
          __func__);
    }
  }
#else
  // ICPP-PATCH-START
  // The chat template machinery is not compiled into the canister, so
  // conversation mode is always off.
  params.conversation_mode = COMMON_CONVERSATION_MODE_DISABLED;
  // ICPP-PATCH-END
#endif

  // print system information
  {
    LOG_INF("\n");
    LOG_INF("%s\n", common_params_get_system_info(params).c_str());
    LOG_INF("\n");
  }

  std::string path_session = params.path_prompt_cache;
  // ICPP-PATCH-START
  // Each principal has their own cache folder
  std::string canister_path_session;
  if (!get_canister_path_session(path_session, principal_id,
                                 canister_path_session, icpp_error_msg)) {
    return 1;
  }
  path_session = canister_path_session;
  // ICPP-PATCH-END
  std::vector<llama_token> session_tokens;

  if (!path_session.empty()) {
    LOG_INF("%s: attempting to load saved session from '%s'\n", __func__,
            path_session.c_str());

    // ICPP-PATCH-START
    // Self-heal: drop a cache this build/model cannot read, and start cold.
    // new_chat does this too, but a caller can reach run_update without a
    // new_chat (a model swap between calls is enough), and llama.cpp handles
    // an unreadable session by THROWING -- which traps the canister and
    // leaves the bad file in place, so every later call re-traps.
    std::string stale_msg;
    if (prompt_cache_discard_if_stale(path_session, stale_msg)) {
      LOG_INF("%s: %s\n", __func__, stale_msg.c_str());
      std::cout << "llama_cpp: " << std::string(__func__) << " - " << stale_msg
                << std::endl;
    }
    // ICPP-PATCH-END

    if (!file_exists(path_session)) {
      LOG_INF("%s: session file does not exist, will create.\n", __func__);
    } else if (file_is_empty(path_session)) {
      LOG_INF(
          "%s: The session file is empty. A new session will be initialized.\n",
          __func__);
    } else {
      // The file exists and is not empty
      session_tokens.resize(n_ctx);
      size_t n_token_count_out = 0;
      const uint64_t ins_load_0 = instruction_counter();
      const bool loaded = llama_state_load_file(
          ctx, path_session.c_str(), session_tokens.data(),
          session_tokens.capacity(), &n_token_count_out);
      ins_load = instruction_counter() - ins_load_0;
      if (!loaded) {
        LOG_ERR("%s: failed to load session file '%s'\n", __func__,
                path_session.c_str());
        // ICPP-PATCH-START
        icpp_error_msg =
            std::format("{}: error: failed to load session file '{}')",
                        __func__, path_session.c_str());
        // ICPP-PATCH-END
        return 1;
      }
      session_tokens.resize(n_token_count_out);
      LOG_INF("%s: loaded a session with prompt size of %d tokens\n", __func__,
              (int)session_tokens.size());
    }
  }

  // ICPP-PATCH: upstream added '&& !params.use_jinja', but jinja/chat templates
  //             are not compiled into the canister, so we keep our own logic.
  // Upstream formula, kept verbatim so there is less to re-merge next upgrade.
  // params.use_jinja is forced false above, so this equals b4531's behavior.
  const bool add_bos = llama_vocab_get_add_bos(vocab) && !params.use_jinja;
  if (!llama_model_has_encoder(model)) {
    // ICPP-PATCH: upstream asserts here; in a canister a failed assert traps.
    // A vocab that adds EOS belongs to an encoder (a BERT-style classifier
    // loaded without --embedding --pooling rank), which cannot generate.
    if (llama_vocab_get_add_eos(vocab)) {
      icpp_error_msg = "The loaded model cannot generate text (its vocab adds "
                       "EOS: an encoder). For a sequence classifier, load it "
                       "with --embedding --pooling rank and use run_classify.";
      return 1;
    }
  }

  LOG_DBG("n_ctx: %d, add_bos: %d\n", n_ctx, add_bos);

  std::vector<llama_token> embd_inp;

#ifndef LLAMA_ICP_NO_CHAT_TEMPLATES
  auto chat_add_and_format = [&chat_msgs,
                              &chat_templates](const std::string &role,
                                               const std::string &content) {
    common_chat_msg new_msg;
    new_msg.role = role;
    new_msg.content = content;
    auto formatted =
        common_chat_format_single(chat_templates.get(), chat_msgs, new_msg,
                                  role == "user", g_params->use_jinja);
    chat_msgs.push_back(new_msg);
    LOG_DBG("formatted: '%s'\n", formatted.c_str());
    return formatted;
  };
#endif

  {
#ifndef LLAMA_ICP_NO_CHAT_TEMPLATES
    auto prompt =
        (params.conversation_mode && params.enable_chat_template)
            // format the system prompt in conversation mode (fallback to default if empty)
            ? chat_add_and_format("system", params.prompt.empty()
                                                ? DEFAULT_SYSTEM_MESSAGE
                                                : params.prompt)
            // otherwise use the prompt as is
            : params.prompt;
#else
    // ICPP-PATCH: no chat templates in a canister -> use the prompt as is
    std::string prompt = params.prompt;
#endif
    if (params.interactive_first || !params.prompt.empty() ||
        session_tokens.empty()) {
      LOG_DBG("tokenize the prompt\n");
      embd_inp = common_tokenize(ctx, prompt, true, true);
    } else {
      LOG_DBG("use session tokens\n");
      embd_inp = session_tokens;
      // ICPP-PATCH-START
      embd_inp_is_session_tokens = true;
      // ICPP-PATCH-END
    }

    // ICPP-PATCH-START
    if (prompt.size() > 0) {
      prompt_remaining = prompt;
    }
    // ICPP-PATCH-END

    LOG_DBG("prompt: \"%s\"\n", prompt.c_str());
    LOG_DBG("tokens: %s\n", string_from(ctx, embd_inp).c_str());
  }

  // Should not run without any tokens
  if (embd_inp.empty()) {
    if (add_bos) {
      embd_inp.push_back(llama_vocab_bos(vocab));
      LOG_WRN("embd_inp was considered empty and bos was added: %s\n",
              string_from(ctx, embd_inp).c_str());
    } else {
      LOG_ERR("input is empty\n");
      return -1;
    }
  }

  // Tokenize negative prompt
  // ICPP-PATCH-START
  // when the prompt is empty, then embd_inp = session_tokens, and all is OK to just keep going.
  if (!embd_inp_is_session_tokens) {
    // ICPP-PATCH-END
    if ((int)embd_inp.size() > n_ctx - 4) {
      LOG_ERR("%s: prompt is too long (%d tokens, max %d)\n", __func__,
              (int)embd_inp.size(), n_ctx - 4);
      // ICPP-PATCH-START
      icpp_error_msg =
          std::format("{}: error: prompt is too long ({} tokens, max {})",
                      __func__, (int)embd_inp.size(), n_ctx - 4);
      // ICPP-PATCH-END
      return 1;
    }
    // ICPP-PATCH-START
  }
  // ICPP-PATCH-END

  // debug message about similarity of saved session, if applicable
  // ICPP-PATCH: upstream b10076 dropped n_matching_session_tokens and
  //             restructured this around 'session_do_save'. Our multi-call
  //             state machine (max_tokens budget) depends on it, so we keep
  //             our own logic and only migrate the KV cache API.
  size_t n_matching_session_tokens = 0;
  if (!session_tokens.empty()) {
    for (llama_token id : session_tokens) {
      if (n_matching_session_tokens >= embd_inp.size() ||
          id != embd_inp[n_matching_session_tokens]) {
        break;
      }
      n_matching_session_tokens++;
    }
    if (params.prompt.empty() && n_matching_session_tokens == embd_inp.size()) {
      LOG_INF("%s: using full prompt from session file\n", __func__);
    } else if (n_matching_session_tokens >= embd_inp.size()) {
      LOG_INF("%s: session file has exact match for prompt!\n", __func__);
    } else if (n_matching_session_tokens < (embd_inp.size() / 2)) {
      LOG_WRN(
          "%s: session file has low similarity to prompt (%zu / %zu tokens); will mostly be reevaluated\n",
          __func__, n_matching_session_tokens, embd_inp.size());
    } else {
      LOG_INF("%s: session file matches %zu / %zu tokens of prompt\n", __func__,
              n_matching_session_tokens, embd_inp.size());
    }

    // remove any "future" tokens that we might have inherited from the previous session
    if (!llama_memory_seq_rm(mem, -1, (llama_pos)n_matching_session_tokens,
                             -1)) {
      LOG_WRN(
          "%s: unable to reuse common prefix (for example, when the memory is recurrent)\n",
          __func__);
    }
  }

  LOG_DBG(
      "recalculate the cached logits (check): embd_inp.size() %zu, n_matching_session_tokens %zu, embd_inp.size() %zu, session_tokens.size() %zu\n",
      embd_inp.size(), n_matching_session_tokens, embd_inp.size(),
      session_tokens.size());

  // if we will use the cache for the full prompt without reaching the end of the cache, force
  // reevaluation of the last token to recalculate the cached logits
  int n_replayed = 0; // ICPP-PATCH
  if (!embd_inp.empty() && n_matching_session_tokens == embd_inp.size() &&
      session_tokens.size() > embd_inp.size()) {
    LOG_DBG(
        "recalculate the cached logits (do): session_tokens.resize( %zu )\n",
        embd_inp.size() - 1);

    session_tokens.resize(embd_inp.size() - 1);

    // ICPP-PATCH-START
    // Also remove that token from the KV cache, like upstream does: the
    // seq_rm above keeps it, and decoding it again would add a second cell at
    // the same position, which changes every token generated after it.
    if (!llama_memory_seq_rm(mem, -1, (llama_pos)(embd_inp.size() - 1), -1)) {
      LOG_WRN("%s: unable to remove the last prompt token from the cache\n",
              __func__);
    }
    // It is decoded again, but it is not a generated token.
    n_replayed = 1;
    // ICPP-PATCH-END
  }

  // ICPP-PATCH-START
  // True while llama_get_logits_ith(ctx, -1) holds the logits after
  // session_tokens.back(): after a decode, or after restoring them below.
  // Only then may they be saved in the cache's .logits sidecar.
  bool logits_valid = false;
  // The session covers the whole prompt, so nothing is decoded before the
  // first sample. The model context is shared, and the session file holds no
  // logits: the context still holds the logits of whatever it decoded last,
  // possibly another caller's. Restore this session's own from the sidecar.
  if (!embd_inp.empty() && n_matching_session_tokens == embd_inp.size() &&
      session_tokens.size() == embd_inp.size()) {
    logits_valid =
        prompt_cache_restore_logits(path_session, ctx, session_tokens);
    // With -n 0 nothing is sampled, so nothing would re-decode the last token:
    // leave the session as it is.
    if (!logits_valid && params.n_predict != 0) {
      // No logits for these bytes (e.g. an uploaded cache): re-decode the last
      // token, like upstream's "recalculate the cached logits" above. Its
      // position leaves the memory first, so it is not stored twice.
      const llama_pos n_keep_pos = (llama_pos)embd_inp.size() - 1;
      if (llama_memory_seq_rm(mem, -1, n_keep_pos, -1)) {
        LOG_WRN("%s: no valid logits sidecar for the session file; "
                "re-decoding its last token\n",
                __func__);
        session_tokens.resize(embd_inp.size() - 1);
        // Count it as decoded, not cached, so the token counts reconcile.
        n_matching_session_tokens = session_tokens.size();
      } else {
        // A recurrent memory cannot drop just the last token. Re-decoding the
        // whole session may not fit in one call, and a partial one would save
        // a shortened session: refuse, and leave the cache as it is.
        LOG_ERR("%s: no valid logits sidecar for the session file, and the "
                "model's recurrent memory cannot re-decode its last token\n",
                __func__);
        icpp_error_msg = std::format(
            "{}: error: the prompt cache has no logits, and this model's "
            "recurrent memory cannot re-decode just its last token; start a "
            "new chat (new_chat) or remove the prompt cache",
            __func__);
        return 1;
      }
    }
  }
  // Write the sidecars that describe the session file just saved. If the save
  // failed, the file may hold old or partial bytes: drop all sidecars, so the
  // cache counts as unstamped and is discarded on its next use (a cold start).
  auto write_session_sidecars = [&](bool session_saved) {
    if (!session_saved) {
      LOG_WRN("%s: failed to save the session file %s; dropping its sidecars\n",
              __func__, path_session.c_str());
      prompt_cache_remove_stamp(path_session);
      return;
    }
    prompt_cache_write_format_stamp(path_session);
    if (logits_valid) {
      prompt_cache_write_logits(path_session, ctx, session_tokens);
    } else {
      prompt_cache_remove_logits(path_session);
    }
  };
  // ICPP-PATCH-END

  // number of tokens to keep when resetting context
  if (params.n_keep < 0 || params.n_keep > (int)embd_inp.size()) {
    params.n_keep = (int)embd_inp.size();
  } else {
    params.n_keep += add_bos; // always keep the BOS token
  }

  if (params.conversation_mode) {
    params.interactive_first = true;
  }

  // enable interactive mode if interactive start is specified
  if (params.interactive_first) {
    params.interactive = true;
  }

  if (params.verbose_prompt) {
    LOG_INF("%s: prompt: '%s'\n", __func__, params.prompt.c_str());
    LOG_INF("%s: number of tokens in prompt = %zu\n", __func__,
            embd_inp.size());
    for (int i = 0; i < (int)embd_inp.size(); i++) {
      LOG_INF("%6d -> '%s'\n", embd_inp[i],
              common_token_to_piece(ctx, embd_inp[i]).c_str());
    }

    if (params.n_keep > add_bos) {
      LOG_INF("%s: static prompt based on n_keep: '", __func__);
      for (int i = 0; i < params.n_keep; i++) {
        LOG_CNT("%s", common_token_to_piece(ctx, embd_inp[i]).c_str());
      }
      LOG_CNT("'\n");
    }
    LOG_INF("\n");
  }

  // ctrl+C handling
  //icpp-patch-begin
  //     {
  // #if defined (__unix__) || (defined (__APPLE__) && defined (__MACH__))
  //         struct sigaction sigint_action;
  //         sigint_action.sa_handler = sigint_handler;
  //         sigemptyset (&sigint_action.sa_mask);
  //         sigint_action.sa_flags = 0;
  //         sigaction(SIGINT, &sigint_action, NULL);
  // #elif defined (_WIN32)
  //         auto console_ctrl_handler = +[](DWORD ctrl_type) -> BOOL {
  //             return (ctrl_type == CTRL_C_EVENT) ? (sigint_handler(SIGINT), true) : false;
  //         };
  //         SetConsoleCtrlHandler(reinterpret_cast<PHANDLER_ROUTINE>(console_ctrl_handler), true);
  // #endif
  //     }
  //icpp-patch-end

  if (params.interactive) {
    LOG_INF("%s: interactive mode on.\n", __func__);

    if (!params.antiprompt.empty()) {
      for (const auto &antiprompt : params.antiprompt) {
        LOG_INF("Reverse prompt: '%s'\n", antiprompt.c_str());
        if (params.verbose_prompt) {
          auto tmp = common_tokenize(ctx, antiprompt, false, true);
          for (int i = 0; i < (int)tmp.size(); i++) {
            LOG_INF("%6d -> '%s'\n", tmp[i],
                    common_token_to_piece(ctx, tmp[i]).c_str());
          }
        }
      }
    }

    if (params.input_prefix_bos) {
      LOG_INF("Input prefix with BOS\n");
    }

    if (!params.input_prefix.empty()) {
      LOG_INF("Input prefix: '%s'\n", params.input_prefix.c_str());
      if (params.verbose_prompt) {
        auto tmp = common_tokenize(ctx, params.input_prefix, true, true);
        for (int i = 0; i < (int)tmp.size(); i++) {
          LOG_INF("%6d -> '%s'\n", tmp[i],
                  common_token_to_piece(ctx, tmp[i]).c_str());
        }
      }
    }

    if (!params.input_suffix.empty()) {
      LOG_INF("Input suffix: '%s'\n", params.input_suffix.c_str());
      if (params.verbose_prompt) {
        auto tmp = common_tokenize(ctx, params.input_suffix, false, true);
        for (int i = 0; i < (int)tmp.size(); i++) {
          LOG_INF("%6d -> '%s'\n", tmp[i],
                  common_token_to_piece(ctx, tmp[i]).c_str());
        }
      }
    }
  }

  // ICPP-PATCH-START
  // common_sampler_init throws on these sampling arguments, and a throw traps
  // the canister: src/wasi-exception-stubs.cpp turns it into a trap, since the
  // canister cannot use Wasm exceptions (a local replica rejects them,
  // README-0005). Check them first and return an Err with upstream's message.
  {
    const std::string err = sampling_args_error(model, sparams);
    if (!err.empty()) {
      icpp_error_msg = err;
      return 1;
    }
  }
  // ICPP-PATCH-END

  // ICPP-PATCH: upstream now takes the sampler from common_init_result, but
  //             that one is owned by the persisted g_llama_init. We create &
  //             free our own sampler for each call instead.
  smpl = common_sampler_init(model, sparams);
  if (!smpl) {
    LOG_ERR("%s: failed to initialize sampling subsystem\n", __func__);
    return 1;
  }

  LOG_INF("sampler seed: %u\n", common_sampler_get_seed(smpl));
  LOG_INF("sampler params: \n%s\n", sparams.print().c_str());
  LOG_INF("sampler chain: %s\n", common_sampler_print(smpl).c_str());

  // ICPP-PATCH: report the context's batch (what decode is actually bounded
  // by), not params.n_batch which is the unused per-call default.
  LOG_INF("generate: n_ctx = %d, n_batch = %d, n_predict = %d, n_keep = %d\n",
          n_ctx, n_batch_ctx, params.n_predict, params.n_keep);

  // group-attention state
  // number of grouped KV tokens so far (used only if params.grp_attn_n > 1)
  int ga_i = 0;

  const int ga_n = params.grp_attn_n;
  const int ga_w = params.grp_attn_w;

  if (ga_n != 1) {
    GGML_ASSERT(ga_n > 0 && "grp_attn_n must be positive"); // NOLINT
    GGML_ASSERT(ga_w % ga_n == 0 &&
                "grp_attn_w must be a multiple of grp_attn_n"); // NOLINT
    //GGML_ASSERT(n_ctx_train % ga_w == 0     && "n_ctx_train must be a multiple of grp_attn_w");    // NOLINT
    //GGML_ASSERT(n_ctx >= n_ctx_train * ga_n && "n_ctx must be at least n_ctx_train * grp_attn_n"); // NOLINT
    LOG_INF("self-extend: n_ctx_train = %d, grp_attn_n = %d, grp_attn_w = %d\n",
            n_ctx_train, ga_n, ga_w);
  }
  LOG_INF("\n");

  if (params.interactive) {
    const char *control_message;
    if (params.multiline_input) {
      control_message =
          " - To return control to the AI, end your input with '\\'.\n"
          " - To return control without starting a new line, end your input with '/'.\n";
    } else {
      control_message =
          " - Press Return to return control to the AI.\n"
          " - To return control without starting a new line, end your input with '/'.\n"
          " - If you want to submit another line, end your input with '\\'.\n";
    }
    LOG_INF("== Running in interactive mode. ==\n");
#if defined(__unix__) || (defined(__APPLE__) && defined(__MACH__)) ||          \
    defined(_WIN32)
    LOG_INF(" - Press Ctrl+C to interject at any time.\n");
#endif
    LOG_INF("%s", control_message);
    if (params.conversation_mode && params.enable_chat_template &&
        params.prompt.empty()) {
      LOG_INF(
          " - Using default system message. To change it, set a different value via -p PROMPT or -f FILE argument.\n");
    }
    LOG_INF("\n");

    is_interacting = params.interactive_first;
  }

  bool is_antiprompt = false;
  bool input_echo = true;
  bool display = true;
  bool need_to_save_session =
      !path_session.empty() && n_matching_session_tokens < embd_inp.size();

  int n_past = 0;
  int n_remain = params.n_predict;
  int n_consumed = 0;
  int n_session_consumed = 0;

  // ICPP-PATCH: prompt_remaining is the part of the prompt not consumed yet
  auto set_prompt_remaining = [&]() {
    prompt_remaining.clear();
    for (size_t k = n_consumed; k < embd_inp.size(); ++k) {
      prompt_remaining +=
          common_token_to_piece(ctx, embd_inp[k], true); // with special tokens
    }
  };

  // ICPP-PATCH-START
  // We can only handle max_tokens evaluations per call
  int n_eval_total = 0;
  // We break out of the while loop below a little bit different at end of generation
  // we actually first go back one more time, to store the eog token in the conversation & cache,
  // while llama.cpp does not do that
  // We do want to break the while loop cleanly, to go through the memory cleanup at the end
  generated_eog = false;
  bool break_while_loop = false;
  // When -n runs out, llama.cpp stops right after sampling the last token, so
  // it is in the output but never decoded. We go back one more time to decode
  // it, so the output, conversation, session file and n_tokens_generated agree,
  // and the next call continues after it instead of sampling it again.
  bool decode_last_sample = false;
  // Whether embd holds a sampled token, which goes to the output, or prompt
  // tokens, which do not (even when it is only one).
  bool embd_sampled = false;
  // ICPP-PATCH-END

  std::vector<int> input_tokens;
  g_input_tokens = &input_tokens;
  std::vector<int> output_tokens;
  g_output_tokens = &output_tokens;
  // std::ostringstream output_ss;     g_output_ss     = &output_ss; // ICPP_PATCH
  g_output_ss = &output_ss; // ICPP-PATCH: we pass this in via argument,
      //             so we can return it to canister caller
  std::ostringstream
      assistant_ss; // for storing current assistant message, used in conversation mode

  // the first thing we will do is to output the prompt, so set color accordingly
  // console::set_display(console::prompt);
  display = params.display_prompt;

  std::vector<llama_token> embd;

  // tokenized antiprompts
  std::vector<std::vector<llama_token>> antiprompt_ids;

  antiprompt_ids.reserve(params.antiprompt.size());
  for (const std::string &antiprompt : params.antiprompt) {
    antiprompt_ids.emplace_back(
        ::common_tokenize(ctx, antiprompt, false, true));
  }

  if (llama_model_has_encoder(model)) {
    int enc_input_size = embd_inp.size();
    llama_token *enc_input_buf = embd_inp.data();

    // ICPP-PATCH: common_batch aborts (a trap) on more tokens than the
    //             context's n_batch, where llama_encode returned an error.
    //             Keep the error: the encoder input is not split in batches.
    if (enc_input_size > n_batch_ctx) {
      LOG_ERR("%s : failed to eval\n", __func__);
      icpp_error_msg = std::format("{}: error: failed to eval (-1-)", __func__);
      return 1;
    }
    common_batch enc_batch =
        common_batch_get_one(ctx, enc_input_buf, enc_input_size);
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_ENCODE, enc_batch.get())) {
      LOG_ERR("%s : failed to eval\n", __func__);
      // ICPP-PATCH-START
      icpp_error_msg = std::format("{}: error: failed to eval (-1-)", __func__);
      // ICPP-PATCH-END
      return 1;
    }

    llama_token decoder_start_token_id = llama_model_decoder_start_token(model);
    if (decoder_start_token_id == LLAMA_TOKEN_NULL) {
      decoder_start_token_id = llama_vocab_bos(vocab);
    }

    embd_inp.clear();
    embd_inp.push_back(decoder_start_token_id);
  }

  while ((n_remain != 0 && !is_antiprompt) || params.interactive ||
         decode_last_sample) { // ICPP-PATCH: decode_last_sample
    // predict
    if (!embd.empty()) {
      // Note: (n_ctx - 4) here is to match the logic for commandline prompt handling via
      // --prompt or --file which uses the same value.
      int max_embd_size = n_ctx - 4;

      // Ensure the input doesn't exceed the context size by truncating embd if necessary.
      if ((int)embd.size() > max_embd_size) {
        const int skipped_tokens = (int)embd.size() - max_embd_size;
        embd.resize(max_embd_size);

        // console::set_display(console::error);
        LOG_WRN("<<input too long: skipped %d token%s>>", skipped_tokens,
                skipped_tokens != 1 ? "s" : "");
        // console::set_display(console::reset);
      }

      if (ga_n == 1) {
        // infinite text generation via context shifting
        // if we run out of context:
        // - take the n_keep first tokens from the original prompt (via n_past)
        // - take half of the last (n_ctx - n_keep) tokens and recompute the logits in batches

        if (n_past + (int)embd.size() >= n_ctx) {
          if (!params.ctx_shift) {
            LOG_DBG(
                "\n\n%s: context full and context shift is disabled => stopping\n",
                __func__);
            break;
          }

          if (params.n_predict == -2) {
            LOG_DBG("\n\n%s: context full and n_predict == -%d => stopping\n",
                    __func__, params.n_predict);
            break;
          }

          const int n_left = n_past - params.n_keep;
          const int n_discard = n_left / 2;

          LOG_DBG(
              "context full, swapping: n_past = %d, n_left = %d, n_ctx = %d, n_keep = %d, n_discard = %d\n",
              n_past, n_left, n_ctx, params.n_keep, n_discard);

          llama_memory_seq_rm(mem, 0, params.n_keep, params.n_keep + n_discard);
          llama_memory_seq_add(mem, 0, params.n_keep + n_discard, n_past,
                               -n_discard);

          n_past -= n_discard;

          LOG_DBG("after swap: n_past = %d\n", n_past);

          LOG_DBG("embd: %s\n", string_from(ctx, embd).c_str());

          LOG_DBG("clear session path\n");
          path_session.clear();
        }
      } else {
        // context extension via Self-Extend
        while (n_past >= ga_i + ga_w) {
          const int ib = (ga_n * ga_i) / ga_w;
          const int bd = (ga_w / ga_n) * (ga_n - 1);
          const int dd = (ga_w / ga_n) - ib * bd - ga_w;

          LOG_DBG("\n");
          LOG_DBG("shift: [%6d, %6d] + %6d -> [%6d, %6d]\n", ga_i, n_past,
                  ib * bd, ga_i + ib * bd, n_past + ib * bd);
          LOG_DBG("div:   [%6d, %6d] / %6d -> [%6d, %6d]\n", ga_i + ib * bd,
                  ga_i + ib * bd + ga_w, ga_n, (ga_i + ib * bd) / ga_n,
                  (ga_i + ib * bd + ga_w) / ga_n);
          LOG_DBG("shift: [%6d, %6d] + %6d -> [%6d, %6d]\n",
                  ga_i + ib * bd + ga_w, n_past + ib * bd, dd,
                  ga_i + ib * bd + ga_w + dd, n_past + ib * bd + dd);

          llama_memory_seq_add(mem, 0, ga_i, n_past, ib * bd);
          llama_memory_seq_div(mem, 0, ga_i + ib * bd, ga_i + ib * bd + ga_w,
                               ga_n);
          llama_memory_seq_add(mem, 0, ga_i + ib * bd + ga_w, n_past + ib * bd,
                               dd);

          n_past -= bd;

          ga_i += ga_w / ga_n;

          LOG_DBG("\nn_past_old = %d, n_past = %d, ga_i = %d\n\n", n_past + bd,
                  n_past, ga_i);
        }
      }

      // try to reuse a matching prefix from the loaded session instead of re-eval (via n_past)
      if (n_session_consumed < (int)session_tokens.size()) {
        size_t i = 0;
        for (; i < embd.size(); i++) {
          if (embd[i] != session_tokens[n_session_consumed]) {
            session_tokens.resize(n_session_consumed);
            break;
          }

          n_past++;
          n_session_consumed++;

          // ICPP-PATCH-START
          // Keep track of the processed conversation tokens and the remaining prompt
          int id = embd[i];
          const std::string token_str =
              common_token_to_piece(ctx, id, params.special);
          conversation_ss << token_str;

          // if (prompt_remaining.find(token_str) == 0) {
          //     prompt_remaining.erase(0, token_str.length());
          // }
          // ICPP-PATCH-END

          if (n_session_consumed >= (int)session_tokens.size()) {
            ++i;
            break;
          }
        }
        if (i > 0) {
          embd.erase(embd.begin(), embd.begin() + i);
        }
      }

      // ICPP-PATCH: upstream replaced this loop with common_prompt_batch_decode,
      //             but we need per-batch control to honor the max_tokens budget
      //             and to track conversation_ss, so we keep our own eval loop.
      int n_eval = 0;
      // ICPP-PATCH: advance by n_eval, not n_batch_ctx: the 1-token probe of
      //             the instruction guard decodes a batch in two steps.
      for (int i = 0; i < (int)embd.size(); i += n_eval) {
        n_eval = (int)embd.size() - i;
        // ICPP-PATCH: clamp to the CONTEXT's batch (see n_batch_ctx above),
        // not params.n_batch -- exceeding it fails the decode (a trap up to
        // b11476, an error since b13298).
        if (n_eval > n_batch_ctx) {
          n_eval = n_batch_ctx;
        }

        // ICPP-PATCH-START
        // We must process the predictions in multiple calls due to IC's instruction limit
        // (counted from the start of embd, also when the probe split it)
        if (max_tokens > 0 && (uint64_t)(i + n_eval) >= max_tokens) {
          n_eval = (int)(max_tokens - i);
        }
        // Or by instructions: decode only what fits before max_instructions,
        // keeping room to save the session file.
        if (instructions_guard) {
          const uint64_t used = instruction_counter() + ICPP_SAVE_RESERVE;
          const double rate = decode_rate > 0 ? decode_rate : g_decode_rate;
          int n_fit = used >= max_instructions ? 0
                      : rate <= 0
                          ? 1
                          : (int)((max_instructions - used) / rate);
          // After a decode, the check below already found room for a token.
          if (n_eval_total > 0) {
            n_fit = std::max(1, n_fit);
          }
          // On the first decode, loading the session left no room. Decoding
          // anyway would trap; returning without progress would make the
          // caller repeat this call forever.
          if (n_fit == 0) {
            icpp_error_msg = std::format(
                "{}: error: no token fits in max_instructions {} after {} "
                "instructions to load the session",
                __func__, max_instructions, instruction_counter());
            return 1;
          }
          if (rate <= 0) {
            // No measured rate: decode 1 token to measure it, then go on with
            // the rest of embd.
            n_eval = 1;
          } else if (n_fit < n_eval) {
            // A clamped batch must end the call, like a max_tokens clamp: the
            // rest of embd is not decoded, and is picked up by the next call.
            n_eval = n_fit;
            instructions_exhausted = true;
          }
        }
        // ICPP-PATCH-END

        LOG_DBG("eval: %s\n", string_from(ctx, embd).c_str());

        common_batch batch = common_batch_get_one(ctx, &embd[i], n_eval);
        const uint64_t ins_decode_0 = instruction_counter();
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
          LOG_ERR("%s : failed to eval\n", __func__);
          // ICPP-PATCH-START
          icpp_error_msg =
              std::format("{}: error: failed to eval (-3-)", __func__);
          // ICPP-PATCH-END
          return 1;
        }
        logits_valid = true; // ICPP-PATCH
        // ICPP-PATCH-START
        const uint64_t ins_this_decode = instruction_counter() - ins_decode_0;
        ins_decode += ins_this_decode;
        decode_rate = std::max(decode_rate, (double)ins_this_decode / n_eval);
        // ICPP-PATCH-END

        n_past += n_eval;

        LOG_DBG("n_past = %d\n", n_past);
        // Display total tokens alongside total time
        if (params.n_print > 0 && n_past % params.n_print == 0) {
          LOG_DBG("\n\033[31mTokens consumed so far = %d / %d \033[0m\n",
                  n_past, n_ctx);
        }

        // ICPP-PATCH-START
        // Keep track of the processed conversation tokens and the remaining prompt
        for (int j = 0; j < n_eval; ++j) {
          int id = embd[i + j];
          const std::string token_str =
              common_token_to_piece(ctx, id, params.special);
          conversation_ss << token_str;

          // if (prompt_remaining.find(token_str) == 0) {
          //     prompt_remaining.erase(0, token_str.length());
          // }
        }

        // We break out of the while loop:
        // (-) if the last token was generated and it was eog
        // (-) if we generated max_tokens, to avoid running into IC's instruction limit
        //
        n_eval_total += n_eval;
        // (-) if the next token would not fit in max_instructions
        if (instructions_guard &&
            instruction_counter() + ICPP_SAVE_RESERVE + decode_rate >
                max_instructions) {
          instructions_exhausted = true;
        }
        if (generated_eog ||
            (max_tokens > 0 && n_eval_total >= max_tokens) ||
            instructions_exhausted) {
          // ICPP-PATCH: the instruction guard can end the call before all of
          // embd is decoded. Its prompt tokens were counted as consumed when
          // they were queued in embd: hand them back to the prompt.
          const int n_undecoded = (int)embd.size() - i - n_eval;
          if (n_undecoded > 0 && n_consumed > 0 &&
              (int)embd_inp.size() >= n_consumed) {
            n_consumed -= n_undecoded;
            set_prompt_remaining();
          }
          // ICPP-PATCH: NOT gated on params.prompt_cache_all. This canister
          // reloads the session file at the start of every run_update (see
          // llama_state_load_file above), so the file — not the in-heap KV
          // cache — carries state between calls. When max_tokens forces a
          // prompt to be ingested over several calls, each call MUST append its
          // freshly-decoded tokens to session_tokens (and save below), or the
          // next call reloads the same short prefix and ingestion never
          // advances (prompt_remaining stalls). prompt_cache_ro still opts out.
          if (!path_session.empty() && !params.prompt_cache_ro) {
            // Append what this call decoded of embd: [0, i + n_eval). i > 0
            // when the probe of the instruction guard split the batch.
            session_tokens.insert(session_tokens.end(), embd.begin(),
                                  embd.begin() + i + n_eval);
            n_session_consumed = session_tokens.size();
          }
          break_while_loop = true;
          break;
        }
        // ICPP-PATCH-END
      }
      // ICPP-PATCH-START
      if (break_while_loop) {
        break;
      }
      // ICPP-PATCH-END

      if (!embd.empty() && !path_session.empty()) {
        session_tokens.insert(session_tokens.end(), embd.begin(), embd.end());
        n_session_consumed = session_tokens.size();
      }
    }
    // ICPP-PATCH-START
    // decode_last_sample: the last sampled token is decoded, we're done.
    if (break_while_loop || decode_last_sample) {
      break;
    }
    // ICPP-PATCH-END

    embd.clear();

    if ((int)embd_inp.size() <= n_consumed && !is_interacting) {
      // optionally save the session on first sample (for faster prompt loading next time)
      if (!path_session.empty() && need_to_save_session &&
          !params.prompt_cache_ro) {
        // ICPP-PATCH-START
        std::string msg = "saving " + std::to_string(session_tokens.size()) +
                          " tokens to session file " + path_session + "\n";
        LOG_INF("%s", msg.c_str());
        // ICPP-PATCH-END
        need_to_save_session = false;
        const bool session_saved = llama_state_save_file(
            ctx, path_session.c_str(), session_tokens.data(),
            session_tokens.size());
        // ICPP-PATCH: re-stamp so the sidecar's layout line matches the bytes
        // just written (a re-load_model with different context flags must
        // discard, not trap; see prompt_cache_discard_if_stale). Also save
        // the logits that go with the bytes.
        write_session_sidecars(session_saved);

        LOG_DBG("saved session to %s\n", path_session.c_str());
      }

      const llama_token id = common_sampler_sample(smpl, ctx, -1);

      common_sampler_accept(smpl, id, /* accept_grammar= */ true);

      // LOG_DBG("last: %s\n", string_from(ctx, smpl->prev.to_vector()).c_str());

      embd.push_back(id);
      embd_sampled = true; // ICPP-PATCH

      // echo this to console
      input_echo = true;

      // decrement remaining sampling budget
      --n_remain;

      LOG_DBG("n_remain: %d\n", n_remain);

      // ICPP-PATCH-START
      // -n ran out: go back one more time, to decode this token
      if (params.n_predict >= 0 && n_remain <= 0 && !params.interactive) {
        decode_last_sample = true;
      }
      // ICPP-PATCH-END
    } else {
      // some user input remains from prompt or interaction, forward it to processing
      LOG_DBG("embd_inp.size(): %d, n_consumed: %d\n", (int)embd_inp.size(),
              n_consumed);
      embd_sampled = false; // ICPP-PATCH
      while ((int)embd_inp.size() > n_consumed) {
        embd.push_back(embd_inp[n_consumed]);

        // push the prompt in the sampling context in order to apply repetition penalties later
        // for the prompt, we don't apply grammar rules
        common_sampler_accept(smpl, embd_inp[n_consumed],
                              /* accept_grammar= */ false);

        ++n_consumed;
        // ICPP-PATCH: bound by the CONTEXT's batch (see n_batch_ctx above), not
        // params.n_batch. This keeps embd at most one batch, so the decode loop
        // below always runs a single chunk (i == 0) and every decoded token is
        // appended to session_tokens.
        if ((int)embd.size() >= n_batch_ctx) {
          break;
        }

        // ICPP-PATCH-START
        if (max_tokens > 0 &&
            n_consumed >= n_matching_session_tokens + max_tokens) {
          std::ostringstream msg_stream;
          msg_stream << "ICPP is breaking the while loop -2- !" << std::endl;
          msg_stream << "- max_tokens                   = "
                     << std::to_string(max_tokens) << std::endl;
          msg_stream << "- n_consumed                   = "
                     << std::to_string(n_consumed) << std::endl;
          msg_stream << "- n_matching_session_tokens    = "
                     << std::to_string(n_matching_session_tokens) << std::endl;
          LOG_INF("%s", msg_stream.str().c_str());
          break;
        }
        // ICPP-PATCH-END
      }
    }

    set_prompt_remaining(); // ICPP-PATCH

    // display text
    if (input_echo && display) {
      for (auto id : embd) {
        const std::string token_str =
            common_token_to_piece(ctx, id, params.special);

        // Console/Stream Output
        LOG("%s", token_str.c_str());

        // Record Displayed Tokens To Log
        // Note: Generated tokens are created one by one hence this check
        // ICPP-PATCH: a 1-token embd may be the rest of the prompt
        if (!embd_sampled) {
          // Incoming Requested Tokens
          input_tokens.push_back(id);
        } else {
          // Outgoing Generated Tokens
          output_tokens.push_back(id);
          output_ss << token_str;
        }
      }
    }

    // reset color to default if there is no pending user input
    if (input_echo && (int)embd_inp.size() == n_consumed) {
      // console::set_display(console::reset);
      display = true;
    }

    // if not currently processing queued inputs;
    if ((int)embd_inp.size() <= n_consumed) {
      // check for reverse prompt in the last n_prev tokens
      if (!params.antiprompt.empty()) {
        const int n_prev = 32;
        const std::string last_output =
            common_sampler_prev_str(smpl, ctx, n_prev);

        is_antiprompt = false;
        // Check if each of the reverse prompts appears at the end of the output.
        // If we're not running interactively, the reverse prompt might be tokenized with some following characters
        // so we'll compensate for that by widening the search window a bit.
        for (std::string &antiprompt : params.antiprompt) {
          size_t extra_padding = params.interactive ? 0 : 2;
          size_t search_start_pos =
              last_output.length() >
                      static_cast<size_t>(antiprompt.length() + extra_padding)
                  ? last_output.length() -
                        static_cast<size_t>(antiprompt.length() + extra_padding)
                  : 0;

          if (last_output.find(antiprompt, search_start_pos) !=
              std::string::npos) {
            if (params.interactive) {
              is_interacting = true;
            }
            is_antiprompt = true;
            break;
          }
        }

        // check for reverse prompt using special tokens
        // avoid calling common_sampler_last() if last_output is empty
        if (!last_output.empty()) {
          llama_token last_token = common_sampler_last(smpl);
          for (std::vector<llama_token> ids : antiprompt_ids) {
            if (ids.size() == 1 && last_token == ids[0]) {
              if (params.interactive) {
                is_interacting = true;
              }
              is_antiprompt = true;
              break;
            }
          }
        }

        if (is_antiprompt) {
          LOG_DBG("found antiprompt: %s\n", last_output.c_str());
        }
      }

      // deal with end of generation tokens in interactive mode
      if (llama_vocab_is_eog(vocab, common_sampler_last(smpl))) {
        LOG_DBG("found an EOG token\n");

        if (params.interactive) {
          if (!params.antiprompt.empty()) {
            // tokenize and inject first reverse prompt
            const auto first_antiprompt =
                common_tokenize(ctx, params.antiprompt.front(), false, true);
            embd_inp.insert(embd_inp.end(), first_antiprompt.begin(),
                            first_antiprompt.end());
            is_antiprompt = true;
          }

#ifndef LLAMA_ICP_NO_CHAT_TEMPLATES
          if (params.enable_chat_template) {
            chat_add_and_format("assistant", assistant_ss.str());
          }
#endif
          is_interacting = true;
          LOG("\n");
        }
      }

      // if current token is not EOG, we add it to current assistant message
      if (params.conversation_mode) {
        const auto id = common_sampler_last(smpl);
        assistant_ss << common_token_to_piece(ctx, id, false);
      }

      if (n_past > 0 && is_interacting) {
        LOG_DBG("waiting for user input\n");

        if (params.conversation_mode) {
          LOG("\n> ");
        }

        if (params.input_prefix_bos) {
          LOG_DBG("adding input prefix BOS token\n");
          embd_inp.push_back(llama_vocab_bos(vocab));
        }

        std::string buffer;
        if (!params.input_prefix.empty() && !params.conversation_mode) {
          LOG_DBG("appending input prefix: '%s'\n",
                  params.input_prefix.c_str());
          LOG("%s", params.input_prefix.c_str());
        }

        // color user input only
        // console::set_display(console::user_input);
        display = params.display_prompt;

        // std::string line;
        // bool another_line = true;
        // do {
        //     another_line = console::readline(line, params.multiline_input);
        //     buffer += line;
        // } while (another_line);

        // done taking input, reset color
        // console::set_display(console::reset);
        display = true;

        // Add tokens to embd only if the input buffer is non-empty
        // Entering a empty line lets the user pass control back
        if (buffer.length() > 1) {
          // append input suffix if any
          if (!params.input_suffix.empty() && !params.conversation_mode) {
            LOG_DBG("appending input suffix: '%s'\n",
                    params.input_suffix.c_str());
            LOG("%s", params.input_suffix.c_str());
          }

          LOG_DBG("buffer: '%s'\n", buffer.c_str());

          const size_t original_size = embd_inp.size();

          if (params.escape) {
            string_process_escapes(buffer);
          }

#ifndef LLAMA_ICP_NO_CHAT_TEMPLATES
          bool format_chat =
              params.conversation_mode && params.enable_chat_template;
          std::string user_inp =
              format_chat ? chat_add_and_format("user", std::move(buffer))
                          : std::move(buffer);
#else
          // ICPP-PATCH: chat templates are not compiled into the canister
          bool format_chat = false;
          std::string user_inp = std::move(buffer);
#endif
          // TODO: one inconvenient of current chat template implementation is that we can't distinguish between user input and special tokens (prefix/postfix)
          const auto line_pfx =
              common_tokenize(ctx, params.input_prefix, false, true);
          const auto line_inp =
              common_tokenize(ctx, user_inp, false, format_chat);
          const auto line_sfx =
              common_tokenize(ctx, params.input_suffix, false, true);

          LOG_DBG("input tokens: %s\n", string_from(ctx, line_inp).c_str());

          // if user stop generation mid-way, we must add EOT to finish model's last response
          if (need_insert_eot && format_chat) {
            llama_token eot = llama_vocab_eot(vocab);
            embd_inp.push_back(eot == LLAMA_TOKEN_NULL ? llama_vocab_eos(vocab)
                                                       : eot);
            need_insert_eot = false;
          }

          embd_inp.insert(embd_inp.end(), line_pfx.begin(), line_pfx.end());
          embd_inp.insert(embd_inp.end(), line_inp.begin(), line_inp.end());
          embd_inp.insert(embd_inp.end(), line_sfx.begin(), line_sfx.end());

          for (size_t i = original_size; i < embd_inp.size(); ++i) {
            const llama_token token = embd_inp[i];
            output_tokens.push_back(token);
            output_ss << common_token_to_piece(ctx, token);
          }

          // reset assistant message
          assistant_ss.str("");

          n_remain -= line_inp.size();
          LOG_DBG("n_remain: %d\n", n_remain);
        } else {
          LOG_DBG("empty line, passing control back\n");
        }

        input_echo = false; // do not echo this again
      }

      if (n_past > 0) {
        if (is_interacting) {
          common_sampler_reset(smpl);
        }
        is_interacting = false;
      }
    }

    // ICPP-PATCH-START : do not set end-of-text with generated_eog if we're still processing inputs
    //                    the token might be an eog token like <im-end>, but it was just part of the prompt
    // if not currently processing queued inputs;
    if ((int)embd_inp.size() <= n_consumed) {
      // ICPP-PATCH-END

      // end of generation
      if (!embd.empty() && llama_vocab_is_eog(vocab, embd.back()) &&
          !(params.interactive)) {
        LOG(" [end of text]\n");
        // break;  // we do not break the loop here, but we do it above
        //           once the eog token has been decoded and added to conversation_ss & session_tokens
        // ICPP-PATCH-START
        generated_eog = true;
        // ICPP-PATCH-END
      }

      // ICPP-PATCH-START : do not set end-of-text with generated_eog if we're still processing inputs
    }
    // ICPP-PATCH-END

    // In interactive mode, respect the maximum number of tokens and drop back to user input when reached.
    // We skip this logic when n_predict == -1 (infinite) or -2 (stop at context size).
    if (params.interactive && n_remain <= 0 && params.n_predict >= 0) {
      n_remain = params.n_predict;
      is_interacting = true;
    }
  }

  // ICPP-PATCH: NOT gated on params.prompt_cache_all (see the max_tokens break
  // above). Because every run_update reloads the session file, the file must be
  // rewritten at the end of every call — otherwise multi-call prompt ingestion
  // (and multi-call generation) can't persist progress between calls and stalls.
  // prompt_cache_ro still opts out of writing the cache.
  if (!path_session.empty() && !params.prompt_cache_ro) {
    LOG("\n%s: saving final output to session file '%s'\n", __func__,
        path_session.c_str());
    const uint64_t ins_save_0 = instruction_counter();
    const bool session_saved =
        llama_state_save_file(ctx, path_session.c_str(), session_tokens.data(),
                              session_tokens.size());
    ins_save = instruction_counter() - ins_save_0;
    // ICPP-PATCH: (re)stamp the sidecar so it always describes the file we
    // just wrote -- format, model AND context layout. Without this, a cache
    // the load above discarded would be re-created unstamped and discarded
    // again on every call (a permanent cold start), and a re-load_model with
    // different context flags would trap instead of cold-starting. Also save
    // the logits that go with the bytes.
    write_session_sidecars(session_saved);
  }

  LOG("\n\n");
  common_perf_print(ctx, smpl);

  // ICPP-PATCH: the sampler, log file and static pointers are
  // released by the CallTeardown guard declared at the top of main_, on this
  // and every early-return path. Do NOT call llama_backend_free() here: the
  // persisted model references quantization tables owned by the backend
  // (freed in icpp_free_model()).

  // Exact token accounting for this call (put on the wire by run.cpp). Uses the
  // robust, consume-based definitions: `n_consumed` counts prompt tokens actually
  // forwarded into decode, independent of the fragile input/output display split.
  // All values are non-negative under normal operation; compute signed to avoid
  // unsigned underflow, then cast to uint64_t.
  // The cached tokens count as consumed even when the loop never ran (-n 0).
  const int64_t consumed =
      std::max((int64_t)n_consumed, (int64_t)n_matching_session_tokens);
  const int64_t decoded_prompt = consumed - (int64_t)n_matching_session_tokens;
  n_prompt_tokens = (uint64_t)embd_inp.size();
  n_prompt_tokens_cached = (uint64_t)n_matching_session_tokens;
  n_prompt_tokens_decoded = (uint64_t)decoded_prompt;
  // ICPP-PATCH: not the replayed prompt token (0 when nothing was decoded)
  n_tokens_generated = (uint64_t)std::max<int64_t>(
      0, (int64_t)n_eval_total - decoded_prompt - n_replayed);
  n_prompt_tokens_remaining =
      (uint64_t)((int64_t)embd_inp.size() - consumed);

  // ICPP-PATCH: whether -n ended this call. Its last sampled token was decoded
  // like the others (see decode_last_sample), and is counted in
  // n_tokens_generated.
  if (n_predict_reached) {
    *n_predict_reached = params.n_predict >= 0 && n_remain <= 0;
  }

  if (decode_rate > 0) g_decode_rate = decode_rate; // ICPP-PATCH

  // ICPP-PATCH: where the instructions of this call went (0 natively)
  std::cout << "llama_cpp: main_ - instructions: clear=" << ins_clear
            << " load=" << ins_load << " decode=" << ins_decode << " ("
            << n_eval_total << " tokens) save=" << ins_save
            << " total=" << instruction_counter()
            << " session_tokens=" << session_tokens.size() << std::endl;

  return 0;
}

// ICPP-PATCH-START:
// functions added for running on IC

llama_context *icpp_persisted_ctx() { return g_ctx_persistent; }

// Function to be called by the canister to free the model which is persisted in Orthogonal Persisted memory
void icpp_free_model() {
  // The static common_init_result owns both the model and the context, so
  // resetting it frees them together. (Upstream no longer allows releasing the
  // model out of it, so we must not call llama_model_free ourselves.)
  g_llama_init.reset();
  decision_reset(); // ICPP-PATCH: its setup points into the freed model

  g_model_persistent = nullptr;
  g_ctx_persistent = nullptr;
  g_decode_rate = 0.0; // ICPP-PATCH: measured on the freed model

  if (g_model) {
    *g_model = nullptr;
    g_model = nullptr;
  }

  // The backend was kept alive for as long as the model existed. Free it now,
  // and allow a subsequent call to main_() to initialize it again.
  llama_backend_free();
  g_backend_initialized = false;

  // No model in memory means not ready: without this, ready() keeps reporting
  // 200 after a failed re-load and the fleet keeps routing inference here.
  ready_for_inference = false;
}

void reset_static_memory() {
  /* Tip: to find what must be reset, use a native debug build and stop here
            in lldb:

        lldb ./build-native/mockic.exe
        (lldb) breakpoint set --name reset_static_memory
        (lldb) run
        (lldb) target variable
    */

  // Avoid dangling pointers in static memory
  // -> The data pointed to is re-created each call
  // -> The data pointed to is cleared automatic, because:
  //    (-) it is a smart pointer (std::unique_ptr)
  //    (-) it is non-static

  g_ctx = nullptr;
  g_smpl = nullptr;
  g_params = nullptr;
  g_output_ss = nullptr;
  g_output_tokens = nullptr;
  g_input_tokens = nullptr;

  // Do not carry over any other values in static memory
  need_insert_eot = false;
  is_interacting = false;
}
// ICPP-PATCH-END
