// load the model, which will be Orthogonally Persisted

#include "model.h"
#include "auth.h"
#include "decision.h"
#include "http.h"
#include "main_.h"
#include "max_tokens.h"
#include "ready.h"
#include "run.h"
#include "upload.h"
#include "utils.h"

#include "arg.h"
#include "common.h"
#include "log.h"

#include <iostream>
#include <string>

#include "ic_api.h"

static void print_usage(int argc, char **argv) {
  // do nothing function
}

// Loads the model of --model, after freeing the loaded one. Refused while a
// full call is in flight.
void load_model() {
  IC_API ic_api(CanisterUpdate{std::string(__func__)}, false);
  if (!has_admin_update_role(ic_api)) {
    send_access_denied_output_record(ic_api);
    return;
  }

  CandidTypePrincipal caller = ic_api.get_caller();
  std::string principal_id = caller.get_text();

  std::string error_msg;

  // Get the data from the wire and prepare arguments for main_
  auto [argc, argv, args] = get_args_for_main(ic_api);

  // --embedding, --pooling (see utils.h) and --decision-pass-store (see
  // decision.h) are not llama-cli args: check the rest here, on a copy, and
  // leave all of them to main_.
  std::vector<char *> argv_check = argv;
  int argc_check = argc;
  EmbeddingArgs embedding_args;
  decision_pass_store pass_store = decision_pass_store::file;
  if (!take_embedding_args(argc_check, argv_check.data(), embedding_args,
                           error_msg) ||
      !take_decision_args(argc_check, argv_check.data(), pass_store,
                          error_msg)) {
    send_output_record_result_error_to_wire(
        ic_api, Http::StatusCode::BadRequest, error_msg);
    return;
  }

  common_params params;
  if (!common_params_parse(argc_check, argv_check.data(), params,
                           LLAMA_EXAMPLE_COMPLETION, print_usage)) {
    error_msg = "Cannot parse args.";
    send_output_record_result_error_to_wire(
        ic_api, Http::StatusCode::InternalServerError, error_msg);
    return;
  }

  if (!params.model.empty()) {
    if (reject_model_change_if_busy(ic_api, __func__)) return;
    // We're going to load a new model, first free the Orthogonally Persisted memory of a previously loaded model
    icpp_free_model();
  } else {
    error_msg = "--model not provided in args. Do not know what model to load.";
    send_output_record_result_error_to_wire(
        ic_api, Http::StatusCode::InternalServerError, error_msg);
    return;
  }

  // Call main_, just like it is called in the llama-cli app
  std::string icpp_error_msg;
  std::ostringstream conversation_ss;
  std::ostringstream output_ss;
  bool load_model_only = true;
  std::string prompt_remaining;
  bool generated_eog = false;
  // main_() also reports exact token accounting; load_model does not use it.
  uint64_t n_prompt_tokens = 0;
  uint64_t n_prompt_tokens_cached = 0;
  uint64_t n_prompt_tokens_decoded = 0;
  uint64_t n_tokens_generated = 0;
  uint64_t n_prompt_tokens_remaining = 0;
  int result = main_(
      argc, argv.data(), principal_id, load_model_only, icpp_error_msg,
      conversation_ss, output_ss, max_tokens_update, prompt_remaining,
      generated_eog, n_prompt_tokens, n_prompt_tokens_cached,
      n_prompt_tokens_decoded, n_tokens_generated, n_prompt_tokens_remaining);

  // Exit if there was an error
  if (result != 0) {
    send_output_record_result_error_to_wire(
        ic_api, Http::StatusCode::InternalServerError, icpp_error_msg);
    return;
  }

  // If we get this far, everything is Ok and ready to be used
  ready_for_inference = true;

  CandidTypeRecord r_out;
  r_out.append("status_code", CandidTypeNat16{Http::StatusCode::OK}); // 200
  r_out.append("conversation", CandidTypeText{""});
  r_out.append("output",
               CandidTypeText{"Model succesfully loaded into memory."});
  r_out.append("error", CandidTypeText{""});
  r_out.append("prompt_remaining", CandidTypeText{""});
  r_out.append("generated_eog", CandidTypeBool{generated_eog});
  ic_api.to_wire(CandidTypeVariant{"Ok", r_out});
}