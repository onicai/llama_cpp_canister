// Native tests for run_decision (decision models), with tinylaya-for-testing:
// a slice of Laya published by ggml-org for llama.cpp's own tests. Its outputs
// are near-uniform, so these tests check the mechanics (validation, access,
// ordering, probabilities, resume across calls), not the answers. Answer
// quality is checked by test/test_decision.py with Julia-1.5 and Laya.
//
// Floats differ between arm64 and x86_64, so the replies are decoded and
// checked value by value instead of comparing Candid hex.
//
// The input hex was encoded with icp-py-core (icp_candid); the PR request is
// the one of llama.cpp PR #29818 (see docs/README-decision-models.md).

#include "test_decision.h"
#include "test_run_update_full.h"

#include "../src/auth.h"
#include "../src/cache_cleanup.h"
#include "../src/decision.h"
#include "../src/max_tokens.h"
#include "../src/model.h"
#include "../src/run.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

namespace {

// A decoded run_decision reply
struct DecisionReply {
  std::string label;     // "Ok" or "Err"
  std::string err_label; // "Other" or "StatusCode"
  std::string err_text;
  uint16_t err_code{0};
  std::vector<std::string> a_ids, a_kinds, a_choice;
  std::vector<double> a_score, a_yes, a_confidence;
  std::vector<std::string> p_question_ids, p_keys;
  std::vector<double> p_probability;
  uint64_t input_tokens{0};
  std::vector<std::string> pending;
  std::optional<uint64_t> state_tokens, state_tokens_remaining; // kev only
  std::optional<std::string> state_key;                         // kev only
  std::optional<uint64_t> instructions; // null in native builds
};

DecisionReply decode_reply(const std::string &hex) {
  DecisionReply r;
  CandidTypeVariant kind_template;
  kind_template.append("choice", CandidTypeNull{});
  kind_template.append("score", CandidTypeNull{});
  kind_template.append("noul", CandidTypeNull{});

  CandidTypeRecord answers;
  answers.append("id", CandidTypeVecText{&r.a_ids});
  answers.append("kind", CandidTypeVecVariant{&kind_template, &r.a_kinds});
  answers.append("choice", CandidTypeVecText{&r.a_choice});
  answers.append("score", CandidTypeVecFloat64{&r.a_score});
  answers.append("yes", CandidTypeVecFloat64{&r.a_yes});
  answers.append("confidence", CandidTypeVecFloat64{&r.a_confidence});

  CandidTypeRecord probabilities;
  probabilities.append("question_id", CandidTypeVecText{&r.p_question_ids});
  probabilities.append("key", CandidTypeVecText{&r.p_keys});
  probabilities.append("probability", CandidTypeVecFloat64{&r.p_probability});

  CandidTypeRecord ok;
  ok.append("answers", CandidTypeVecRecord{&answers});
  ok.append("probabilities", CandidTypeVecRecord{&probabilities});
  ok.append("input_tokens", CandidTypeNat64{&r.input_tokens});
  ok.append("pending", CandidTypeVecText{&r.pending});
  ok.append("state_tokens", CandidTypeOptNat64{&r.state_tokens});
  ok.append("state_tokens_remaining",
            CandidTypeOptNat64{&r.state_tokens_remaining});
  ok.append("state_key", CandidTypeOptText{&r.state_key});
  ok.append("instructions", CandidTypeOptNat64{&r.instructions});

  CandidTypeVariant err{&r.err_label};
  err.append("Other", CandidTypeText{&r.err_text});
  err.append("StatusCode", CandidTypeNat16{&r.err_code});

  CandidTypeVariant result{&r.label};
  result.append("Ok", ok);
  result.append("Err", err);

  CandidArgs args;
  args.append(result);
  CandidDeserialize(hex, args);
  return r;
}

int g_failures = 0;

void check(bool ok, const std::string &what) {
  if (!ok) {
    ++g_failures;
    std::cout << "FAIL - test_decision: " << what << std::endl;
  }
}

// Calls run_decision (or `method`) with a hex request; returns the reply.
DecisionReply call(MockIC &mockIC, const std::string &name,
                   const std::string &input, const std::string &caller,
                   void (*method)() = run_decision) {
  std::string out;
  mockIC.run_test(std::string("test_decision: ") + name, method, input, "",
                  false, caller, &out);
  return decode_reply(out);
}

void expect_error(MockIC &mockIC, const std::string &name,
                  const std::string &input, const std::string &caller,
                  const std::string &message) {
  const DecisionReply r = call(mockIC, name, input, caller);
  check(r.label == "Err" && r.err_label == "Other" && r.err_text == message,
        name + ": expected Err '" + message + "', got " + r.label + " '" +
            r.err_text + "'");
}

// Structure of a complete answer to the PR request (5 questions)
void check_pr_answers(const DecisionReply &r, const std::string &name) {
  const std::vector<std::string> ids{"intent", "urgent", "frustration",
                                     "refund", "team"};
  const std::vector<std::string> kinds{"choice", "noul", "score", "noul",
                                       "choice"};
  check(r.label == "Ok", name + ": not Ok: " + r.err_text);
  check(r.a_ids == ids, name + ": answer ids not in request order");
  check(r.a_kinds == kinds, name + ": answer kinds");
  check(r.pending.empty(), name + ": pending not empty");
  for (size_t i = 0; i < r.a_ids.size(); i++) {
    double sum = 0.0, p_best = -1.0;
    std::string best;
    size_t n = 0;
    for (size_t j = 0; j < r.p_keys.size(); j++) {
      if (r.p_question_ids[j] != r.a_ids[i]) continue;
      sum += r.p_probability[j];
      ++n;
      if (r.p_probability[j] > p_best) {
        p_best = r.p_probability[j];
        best = r.p_keys[j];
      }
    }
    check(std::fabs(sum - 1.0) < 1e-6,
          name + ": probabilities of " + r.a_ids[i] + " do not sum to 1");
    const size_t n_expected = r.a_ids[i] == "intent"        ? 4
                              : r.a_ids[i] == "frustration" ? 4
                              : r.a_ids[i] == "team"        ? 10
                                                            : 2;
    check(n == n_expected, name + ": number of options of " + r.a_ids[i]);
    if (r.a_kinds[i] == "choice") {
      check(r.a_choice[i] == best, name + ": choice of " + r.a_ids[i] +
                                       " is not the most probable option");
    }
    if (r.a_kinds[i] == "noul") {
      check(r.a_yes[i] >= 0.0 && r.a_yes[i] <= 1.0,
            name + ": yes of " + r.a_ids[i] + " out of [0, 1]");
    }
    if (r.a_kinds[i] == "score") {
      check(r.a_score[i] >= 0.0 && r.a_score[i] <= 3.0,
            name + ": score of " + r.a_ids[i] + " out of [0, 3]");
    }
  }
}

// The files of a principal, or of one of its scopes, whose name starts with
// `prefix` and has `extension` (native runs keep them in .canister_cache)
std::vector<std::filesystem::path> session_files(const std::string &principal,
                                                 const std::string &scope,
                                                 const std::string &prefix,
                                                 const std::string &extension) {
  std::vector<std::filesystem::path> out;
  std::error_code ec;
  const std::string dir = ".canister_cache/" + principal + "/sessions" +
                          (scope.empty() ? "" : "/" + scope);
  for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end;
       it.increment(ec)) {
    if (it->path().filename().string().rfind(prefix, 0) == 0 &&
        it->path().extension() == extension) {
      out.push_back(it->path());
    }
  }
  return out;
}

// The stored states (kev, julia-2)
std::vector<std::filesystem::path>
stored_states(const std::string &principal, const std::string &scope = "") {
  return session_files(principal, scope, "decision-state-", ".session");
}

// The julia-2 questions that are decoded in part
std::vector<std::filesystem::path>
stored_questions(const std::string &principal, const std::string &scope = "") {
  return session_files(principal, scope, "decision-question-", ".session");
}

// The laya pass files (a pass over several calls) of a principal, in its
// sessions directory or in a scope below it
std::vector<std::filesystem::path> pass_files(const std::string &principal,
                                              const std::string &scope = "") {
  return session_files(principal, scope, "", ".pass");
}

size_t count_pass_files(const std::string &principal,
                        const std::string &scope = "") {
  return pass_files(principal, scope).size();
}

// A pass file in the layout of decision.cpp (pass_save): magic, version,
// load id, layer, n_tokens, n_embd, id size, id, then `n_floats` zero floats
std::string pass_bytes(uint32_t magic, uint32_t version, uint64_t load_id,
                       int32_t layer, int32_t n_tokens, int32_t n_embd,
                       uint32_t id_size, const std::string &id,
                       size_t n_floats) {
  std::string b;
  auto put = [&b](const void *p, size_t n) {
    b.append(static_cast<const char *>(p), n);
  };
  put(&magic, 4);
  put(&version, 4);
  put(&load_id, 8);
  put(&layer, 4);
  put(&n_tokens, 4);
  put(&n_embd, 4);
  put(&id_size, 4);
  b += id;
  b.append(n_floats * sizeof(float), '\0');
  return b;
}

// Answers `request` with run_decision calls until nothing is pending; returns
// the last reply and the number of calls in `calls`. Every call must stay
// within `budget` input tokens (0: not checked).
DecisionReply call_until_done(MockIC &mockIC, const std::string &name,
                              const std::string &request,
                              const std::string &caller, int max_calls,
                              int &calls, uint64_t budget = 0) {
  DecisionReply r;
  calls = 0;
  do {
    r = call(mockIC, name + " " + std::to_string(++calls), request, caller);
    check(budget == 0 || r.input_tokens <= budget,
          name + ": a call evaluated " + std::to_string(r.input_tokens) +
              " tokens, over the budget of " + std::to_string(budget));
  } while (r.label == "Ok" && !r.pending.empty() && calls < max_calls);
  return r;
}

void remove_stored_states(const std::string &principal,
                          const std::string &scope = "") {
  for (const auto &path : stored_states(principal, scope)) {
    std::error_code ec;
    std::filesystem::remove(path, ec);
    std::filesystem::remove(path.string() + ".icppfmt", ec);
    std::filesystem::remove(path.string() + ".pin", ec);
  }
}

// A dummy stored state (eviction only looks at names and mtimes)
void dummy_state(const std::string &dir, const std::string &name,
                 std::chrono::hours age,
                 const std::string &prefix = "decision-state-") {
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  const std::string path = dir + "/" + prefix + name + ".session";
  std::ofstream(path) << "not a session file";
  std::filesystem::last_write_time(
      path, std::filesystem::file_time_type::clock::now() - age, ec);
  check(!ec, "could not set the mtime of " + path);
}

// Calls an endpoint that returns StatusCodeRecordResult; returns "Ok" or the
// error text
std::string status_call(MockIC &mockIC, const std::string &name, void (*fn)(),
                        const CandidType &arg, const std::string &caller) {
  std::string out;
  mockIC.run_test(std::string("test_decision: ") + name, fn,
                  CandidSerialize(arg).as_hex_string(), "", false, caller,
                  &out);
  std::string label, err_label, err_text;
  uint16_t status_code{0}, err_code{0};
  CandidTypeRecord ok;
  ok.append("status_code", CandidTypeNat16{&status_code});
  CandidTypeVariant err{&err_label};
  err.append("Other", CandidTypeText{&err_text});
  err.append("StatusCode", CandidTypeNat16{&err_code});
  CandidTypeVariant result{&label};
  result.append("Ok", ok);
  result.append("Err", err);
  CandidArgs args;
  args.append(result);
  CandidDeserialize(out, args);
  return label == "Ok" && status_code == 200 ? "Ok" : err_text;
}

CandidTypeRecord pin_arg(const std::string &scope, const std::string &key,
                         uint64_t until_ns) {
  CandidTypeRecord r;
  r.append("scope", CandidTypeText{scope});
  r.append("state_key", CandidTypeText{key});
  r.append("until_ns", CandidTypeNat64{until_ns});
  return r;
}

CandidTypeRecord unpin_arg(const std::string &scope, const std::string &key) {
  CandidTypeRecord r;
  r.append("scope", CandidTypeText{scope});
  r.append("state_key", CandidTypeText{key});
  return r;
}

std::string read_file(const std::filesystem::path &path) {
  std::ifstream in(path, std::ios::binary);
  std::stringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

// Re-sends the request until nothing is pending; returns every reply
std::vector<DecisionReply> call_all(MockIC &mockIC, const std::string &name,
                                    const std::string &input,
                                    const std::string &caller) {
  std::vector<DecisionReply> replies;
  for (int i = 0; i < 30; i++) {
    replies.push_back(
        call(mockIC, name + " " + std::to_string(i + 1), input, caller));
    if (replies.back().label != "Ok" || replies.back().pending.empty()) {
      break;
    }
  }
  return replies;
}

// The cost model of laya windows (decision.h): the canister runs it only
// where it counts instructions, so it is checked here on its own
void test_laya_cost() {
  auto near = [](double a, double b) { return std::fabs(a - b) < 1e-9; };

  // --- cost_line: fixed + rate * x through the lowest and highest x
  cost_line c;
  check(!c.known() && c.estimate(100) == 0, "cost_line: unknown at first");
  // one measurement: a rate through the origin, with the 10% margin
  c.measured(10, 150);
  check(near(c.estimate(10), 1.1 * 150) && near(c.estimate(20), 1.1 * 300),
        "cost_line: one measurement");
  // two: the line through them, fixed 50 + 10 per unit
  c.measured(30, 350);
  check(near(c.raw(20), 250) && near(c.estimate(30), 1.1 * 350),
        "cost_line: two measurements");
  // a lower x replaces the low end, a higher one the high end; one in between
  // changes nothing
  c.measured(20, 1000);
  check(near(c.raw(20), 250), "cost_line: a middle measurement");
  c.measured(5, 90);
  check(near(c.raw(30), 38 + 10.4 * 30), "cost_line: a lower end");
  c.measured(40, 500);
  check(near(c.raw(40), 500), "cost_line: a higher end");
  // the same x again: the latest measurement counts
  cost_line same;
  same.measured(10, 100);
  same.measured(10, 120);
  check(near(same.raw(10), 120), "cost_line: the same x again");
  // never below zero: a falling line has no rate, a steep one no fixed part
  cost_line falling;
  falling.measured(10, 200);
  falling.measured(30, 100);
  check(near(falling.raw(30), 200) && near(falling.raw(1000), 200),
        "cost_line: a falling line keeps the larger fixed cost");
  cost_line steep;
  steep.measured(10, 10);
  steep.measured(30, 330);
  check(near(steep.raw(30), 16 * 30), "cost_line: no negative fixed part");

  // --- laya_cost: encoder layers (x = n * layers) and the head (x = n)
  laya_cost l;
  check(!l.known() && l.estimate(100, 3, false) == 0 &&
            l.estimate(100, 0, true) == 0,
        "laya_cost: unknown at first");
  l.measured(32, 0, true, 3200); // the head probe: 100 per token
  check(l.head.known() && !l.enc.known() && near(l.head.raw(64), 6400) &&
            l.estimate(64, 1, true) == 0,
        "laya_cost: the head alone");
  l.measured(100, 1, false, 1000); // one encoder layer: 10 per token-layer
  check(l.known() && near(l.enc.raw(100 * 5), 5000) &&
            near(l.estimate(100, 5, true), 1.1 * 5000 + 1.1 * 10000),
        "laya_cost: encoder layers and the head");
  // a window of layers and the head: the head gets what the layers do not
  laya_cost split_head;
  split_head.measured(100, 2, false, 2000);
  split_head.measured(100, 2, true, 2000 + 12000);
  check(near(split_head.head.raw(100), 12000),
        "laya_cost: the head split from a window with layers");
  // and the layers what the head does not
  laya_cost split_enc;
  split_enc.measured(50, 0, true, 5000);
  split_enc.measured(100, 3, true, 10000 + 3000);
  check(near(split_enc.enc.raw(300), 3000),
        "laya_cost: the layers split from a window with the head");
  // nothing known: a window of both teaches nothing
  laya_cost neither;
  neither.measured(100, 3, true, 13000);
  check(!neither.enc.known() && !neither.head.known(),
        "laya_cost: a window of both, with nothing known");
}

} // namespace

void test_decision(MockIC &mockIC) {
  test_laya_cost();
  std::string controller{MOCKIC_CONTROLLER};
  std::string anonymous{"2vxsx-fae"};
  bool silent_on_trap = true;

  const std::string PR_REQUEST =
      "4449444c076c0391ecada008018dcddc9e0b02dee6f8ff0d056b02c8dc858a0371cdf1cbbe03716d036c03dbb70171d4c2a7b80404a5adfee906716b03d8b1a8c8047fd2e6e5c6077fe1febe850c7f6d066c039f93c60271fc91f4f8057194a5a3a60b7101000098017b226d657373616765223a202248692c204920776173206368617267656420747769636520666f72206d79206f7264657220233434373120616e6420492077616e74206120726566756e642e222c2022706c616e223a202270726f222c20226f72646572223a207b226964223a20343437312c20226974656d73223a205b2270686f6e652063617365222c202263686172676572225d7d7d0506696e74656e74021c5768617420646f65732074686520637573746f6d65722077616e743f06757267656e740027446f65732074686973206e65656420612068756d616e2077697468696e2074686520686f75723f0b6672757374726174696f6e011f486f7720667275737472617465642069732074686520637573746f6d65723f06726566756e6400164973206120726566756e64207265717565737465643f047465616d020b5768696368207465616d3f1406726566756e641077616e7473206d6f6e6579206261636b06696e74656e740663616e63656c1877616e747320746f2063616e63656c20616e206f7264657206696e74656e7405747261636b1f77616e747320746f206b6e6f7720776865726520616e206f7264657220697306696e74656e74056f746865720d616e797468696e6720656c736506696e74656e740463616c6d000b6672757374726174696f6e0e6d696c646c7920616e6e6f796564000b6672757374726174696f6e07616e6e6f796564000b6672757374726174696f6e05616e677279000b6672757374726174696f6e0474727565136d6f6e6579206261636b2069732061736b656406726566756e640566616c7365166e6f206d6f6e6579206261636b2069732061736b656406726566756e640762696c6c696e6700047465616d087368697070696e6700047465616d09746563686e6963616c00047465616d0573616c657300047465616d056c6567616c00047465616d0772657475726e7300047465616d05667261756400047465616d086163636f756e747300047465616d09726574656e74696f6e00047465616d056f7468657200047465616d";
  const std::string INTENT_ONLY =
      "4449444c076c0391ecada008018dcddc9e0b02dee6f8ff0d056b02c8dc858a0371cdf1cbbe03716d036c03dbb70171d4c2a7b80404a5adfee906716b03d8b1a8c8047fd2e6e5c6077fe1febe850c7f6d066c039f93c60271fc91f4f8057194a5a3a60b7101000098017b226d657373616765223a202248692c204920776173206368617267656420747769636520666f72206d79206f7264657220233434373120616e6420492077616e74206120726566756e642e222c2022706c616e223a202270726f222c20226f72646572223a207b226964223a20343437312c20226974656d73223a205b2270686f6e652063617365222c202263686172676572225d7d7d0106696e74656e74021c5768617420646f65732074686520637573746f6d65722077616e743f0406726566756e641077616e7473206d6f6e6579206261636b06696e74656e740663616e63656c1877616e747320746f2063616e63656c20616e206f7264657206696e74656e7405747261636b1f77616e747320746f206b6e6f7720776865726520616e206f7264657220697306696e74656e74056f746865720d616e797468696e6720656c736506696e74656e74";
  const std::string ERR_NO_QUESTIONS =
      "4449444c076c0391ecada008018dcddc9e0b02dee6f8ff0d056b02c8dc858a0371cdf1cbbe03716d036c03dbb70171d4c2a7b80404a5adfee906716b03d8b1a8c8047fd2e6e5c6077fe1febe850c7f6d066c039f93c60271fc91f4f8057194a5a3a60b710100010568656c6c6f0000";
  const std::string ERR_UNKNOWN_QUESTION_ID =
      "4449444c076c0391ecada008018dcddc9e0b02dee6f8ff0d056b02c8dc858a0371cdf1cbbe03716d036c03dbb70171d4c2a7b80404a5adfee906716b03d8b1a8c8047fd2e6e5c6077fe1febe850c7f6d066c039f93c60271fc91f4f8057194a5a3a60b710100010568656c6c6f010171020657686963683f0201610001710162000178";
  const std::string ERR_CHOICE_NO_OPTIONS =
      "4449444c076c0391ecada008018dcddc9e0b02dee6f8ff0d056b02c8dc858a0371cdf1cbbe03716d036c03dbb70171d4c2a7b80404a5adfee906716b03d8b1a8c8047fd2e6e5c6077fe1febe850c7f6d066c039f93c60271fc91f4f8057194a5a3a60b710100010568656c6c6f010171020657686963683f00";
  const std::string ERR_SCORE_ONE_LEVEL =
      "4449444c076c0391ecada008018dcddc9e0b02dee6f8ff0d056b02c8dc858a0371cdf1cbbe03716d036c03dbb70171d4c2a7b80404a5adfee906716b03d8b1a8c8047fd2e6e5c6077fe1febe850c7f6d066c039f93c60271fc91f4f8057194a5a3a60b710100010568656c6c6f0101730104486f773f01036c6f77000173";
  const std::string ERR_NOUL_BAD_KEY =
      "4449444c076c0391ecada008018dcddc9e0b02dee6f8ff0d056b02c8dc858a0371cdf1cbbe03716d036c03dbb70171d4c2a7b80404a5adfee906716b03d8b1a8c8047fd2e6e5c6077fe1febe850c7f6d066c039f93c60271fc91f4f8057194a5a3a60b710100010568656c6c6f01016e00045965733f01056d6179626500016e";
  const std::string ERR_BAD_JSON_STATE =
      "4449444c076c0391ecada008018dcddc9e0b02dee6f8ff0d056b02c8dc858a0371cdf1cbbe03716d036c03dbb70171d4c2a7b80404a5adfee906716b03d8b1a8c8047fd2e6e5c6077fe1febe850c7f6d066c039f93c60271fc91f4f8057194a5a3a60b71010000017b010171020657686963683f010161000171";
  // The PR of ERR_BAD_JSON_STATE with a state of 129 nested arrays: one level
  // past COMMON_RECURSIVE_LIMIT, where the decision walkers would recurse
  const std::string ERR_DEEP_JSON_STATE =
      "4449444c076c0391ecada008018dcddc9e0b02dee6f8ff0d056b02c8dc858a0371cdf1cbbe03716d036c03dbb70171d4c2a7b80404a5adfee906716b03d8b1a8c8047fd2e6e5c6077fe1febe850c7f6d066c039f93c60271fc91f4f8057194a5a3a60b7101000082025b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5b5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d5d010171020657686963683f010161000171";
  const std::string ERR_DUPLICATE_ID =
      "4449444c076c0391ecada008018dcddc9e0b02dee6f8ff0d056b02c8dc858a0371cdf1cbbe03716d036c03dbb70171d4c2a7b80404a5adfee906716b03d8b1a8c8047fd2e6e5c6077fe1febe850c7f6d066c039f93c60271fc91f4f8057194a5a3a60b710100010568656c6c6f020171020657686963683f0171020657686963683f010161000171";
  const std::string LOAD_TINYLAYA =
      "4449444c026c01dd9ad28304016d71010009072d2d6d6f64656c486d6f64656c732f67676d6c2d6f72672f74696e796c6179612d666f722d74657374696e672d676775662f74696e796c6179612d666f722d74657374696e672d51385f302e676775660b2d2d6e6f2d7761726d7570022d630432303438022d620432303438032d75620432303438";
  const std::string LOAD_JULIA =
      "4449444c026c01dd9ad28304016d71010009072d2d6d6f64656c2f6d6f64656c732f6f6e696361692f4a756c69612d312e352d474755462f4a756c69612d312e352d6633322e676775660b2d2d6e6f2d7761726d7570022d630432303438022d620432303438032d75620432303438";
  const std::string RUN_UPDATE_LOAD_TINYLAYA =
      "4449444c026c01dd9ad28304016d7101000f072d2d6d6f64656c486d6f64656c732f67676d6c2d6f72672f74696e796c6179612d666f722d74657374696e672d676775662f74696e796c6179612d666f722d74657374696e672d51385f302e676775660b2d2d6e6f2d7761726d7570022d630432303438022d620432303438032d756204323034380e2d2d70726f6d70742d63616368650e6465636973696f6e2e6361636865022d70026869022d6e0131";
  const std::string LOAD_STORIES =
      "4449444c026c01dd9ad28304016d71010003072d2d6d6f64656c1d6d6f64656c732f73746f726965733236304b746f6b3531322e676775660b2d2d6e6f2d7761726d7570";
  const std::string MAX_TOKENS_0 =
      "4449444c016c02deb5daad0478f3a29d8e0778010000000000000000000000000000000000";
  const std::string MAX_TOKENS_250 =
      "4449444c016c02deb5daad0478f3a29d8e07780100fa00000000000000fa00000000000000";
  const std::string RUN_UPDATE_HI =
      "4449444c026c01dd9ad28304016d710100060e2d2d70726f6d70742d63616368650e6465636973696f6e2e6361636865022d70026869022d6e0131";
  const std::string MAX_TOKENS_20 =
      "4449444c016c02deb5daad0478f3a29d8e0778010014000000000000001400000000000000";
  const std::string MAX_TOKENS_4 =
      "4449444c016c02deb5daad0478f3a29d8e0778010004000000000000000400000000000000";
  const std::string LOAD_JULIA_MEMORY =
      "4449444c026c01dd9ad28304016d7101000b072d2d6d6f64656c2f6d6f64656c732f6f6e696361692f4a756c69612d312e352d474755462f4a756c69612d312e352d6633322e676775660b2d2d6e6f2d7761726d7570022d630432303438022d620432303438032d75620432303438152d2d6465636973696f6e2d706173732d73746f7265066d656d6f7279";
  const std::string INTENT_ONLY_SCOPED =
      "4449444c086c0494e3e5c6070191ecada008028dcddc9e0b03dee6f8ff0d066e716b02c8dc858a0371cdf1cbbe03716d046c03dbb70171d4c2a7b80405a5adfee906716b03d8b1a8c8047fd2e6e5c6077fe1febe850c7f6d076c039f93c60271fc91f4f8057194a5a3a60b710100010777696e646f77730098017b226d657373616765223a202248692c204920776173206368617267656420747769636520666f72206d79206f7264657220233434373120616e6420492077616e74206120726566756e642e222c2022706c616e223a202270726f222c20226f72646572223a207b226964223a20343437312c20226974656d73223a205b2270686f6e652063617365222c202263686172676572225d7d7d0106696e74656e74021c5768617420646f65732074686520637573746f6d65722077616e743f0406726566756e641077616e7473206d6f6e6579206261636b06696e74656e740663616e63656c1877616e747320746f2063616e63656c20616e206f7264657206696e74656e7405747261636b1f77616e747320746f206b6e6f7720776865726520616e206f7264657220697306696e74656e74056f746865720d616e797468696e6720656c736506696e74656e74";
  const std::string MAX_TOKENS_2_63 =
      "4449444c016c02deb5daad0478f3a29d8e0778010000000000000000000000000000000080";
  const std::string LOAD_JULIA_FILE =
      "4449444c026c01dd9ad28304016d7101000b072d2d6d6f64656c2f6d6f64656c732f6f6e696361692f4a756c69612d312e352d474755462f4a756c69612d312e352d6633322e676775660b2d2d6e6f2d7761726d7570022d630432303438022d620432303438032d75620432303438152d2d6465636973696f6e2d706173732d73746f72650466696c65";
  const std::string LOAD_JULIA_NO_STORE_VALUE =
      "4449444c026c01dd9ad28304016d7101000a072d2d6d6f64656c2f6d6f64656c732f6f6e696361692f4a756c69612d312e352d474755462f4a756c69612d312e352d6633322e676775660b2d2d6e6f2d7761726d7570022d630432303438022d620432303438032d75620432303438152d2d6465636973696f6e2d706173732d73746f7265";
  const std::string LOAD_TINYLAYA_BAD_STORE =
      "4449444c026c01dd9ad28304016d7101000b072d2d6d6f64656c486d6f64656c732f67676d6c2d6f72672f74696e796c6179612d666f722d74657374696e672d676775662f74696e796c6179612d666f722d74657374696e672d51385f302e676775660b2d2d6e6f2d7761726d7570022d630432303438022d620432303438032d75620432303438152d2d6465636973696f6e2d706173732d73746f726505626f677573";

  // --- a chat model is not a decision model
  mockIC.run_test("test_decision: load stories260K", load_model, LOAD_STORIES,
                  "", silent_on_trap, controller);
  expect_error(mockIC, "chat model", PR_REQUEST, controller,
               "the loaded model is not a decision model");

  // --- load the decision model
  mockIC.run_test("test_decision: load tinylaya", load_model, LOAD_TINYLAYA, "",
                  silent_on_trap, controller);

  // --- access
  {
    const DecisionReply r = call(mockIC, "anonymous", PR_REQUEST, anonymous);
    check(r.label == "Err" && r.err_text == "Access Denied",
          "anonymous: expected Access Denied, got " + r.err_text);
  }

  // --- input validation (no forward pass is run)
  expect_error(mockIC, "no questions", ERR_NO_QUESTIONS, controller,
               "questions: must not be empty");
  expect_error(mockIC, "unknown question id", ERR_UNKNOWN_QUESTION_ID,
               controller, "options: question_id 'x' is not a question id");
  expect_error(mockIC, "choice without options", ERR_CHOICE_NO_OPTIONS,
               controller,
               "questions.q: a choice question needs at least one option");
  expect_error(mockIC, "score with one level", ERR_SCORE_ONE_LEVEL, controller,
               "questions.s: a score question needs 2 to 10 levels");
  expect_error(mockIC, "noul with a bad key", ERR_NOUL_BAD_KEY, controller,
               "questions.n: a noul option key must be 'true' or 'false'");
  expect_error(mockIC, "invalid Json state", ERR_BAD_JSON_STATE, controller,
               "state: Json is not valid JSON");
  expect_error(mockIC, "Json state too deep", ERR_DEEP_JSON_STATE, controller,
               "state: JSON is nested more than 128 levels deep");
  expect_error(mockIC, "duplicate question id", ERR_DUPLICATE_ID, controller,
               "questions.q: duplicate id");

  // --- no generation on a decision model: Err 400 "The loaded model is a
  //     decision model: use run_decision."
  mockIC.run_test(
      "test_decision: run_update on a decision model", run_update,
      RUN_UPDATE_HI,
      "4449444c026b01c5fed201016c06819e846471838fe5800671c897a79907"
      "719aa1b2f90c7adb92a2c90d71cdd9e6b30e7e010000000037546865206c6f61646564206d6f64656c2069732061206465636973696f6e206d6f64656c3a207573652072756e5f6465636973696f6e2e90010000",
      silent_on_trap, controller);

  // --- a decision model loaded by run_update itself (--model in its args):
  //     no generation, and run_decision serves it afterwards
  mockIC.run_test("test_decision: load stories260K again", load_model,
                  LOAD_STORIES, "", silent_on_trap, controller);
  {
    std::string out;
    mockIC.run_test("test_decision: run_update --model tinylaya", run_update,
                    RUN_UPDATE_LOAD_TINYLAYA, "", silent_on_trap, controller,
                    &out);
    const std::string expected_hex_text =
        "72756e5f6465636973696f6e"; // "run_decision" in the error message
    check(out.find(expected_hex_text) != std::string::npos,
          "run_update --model <decision model>: expected the 'use "
          "run_decision' error");
    const DecisionReply r =
        call(mockIC, "after run_update --model", INTENT_ONLY, controller);
    check(r.label == "Ok" && r.pending.empty(),
          "after run_update --model: run_decision did not serve the decision "
          "model: " +
              r.err_text);
  }

  // --- the whole request in one call (no budget)
  mockIC.run_test("test_decision: no budget", set_max_tokens, MAX_TOKENS_0, "",
                  silent_on_trap, controller);
  const DecisionReply full = call(mockIC, "one call", PR_REQUEST, controller);
  check_pr_answers(full, "one call");
  check(full.input_tokens > 0, "one call: input_tokens is 0");

  // --- the same request over several calls (resume)
  mockIC.run_test("test_decision: budget 250", set_max_tokens, MAX_TOKENS_250,
                  "", silent_on_trap, controller);
  DecisionReply r = call(mockIC, "resume 1", PR_REQUEST, controller);
  check(r.label == "Ok" && !r.pending.empty(),
        "resume 1: expected pending questions");
  check(r.input_tokens > 0 && r.input_tokens <= 250,
        "resume 1: input_tokens not within the budget");
  check(r.a_ids.size() + r.pending.size() == 5,
        "resume 1: answers + pending != 5");
  int calls = 1;
  while (r.label == "Ok" && !r.pending.empty() && calls < 10) {
    r = call(mockIC, "resume " + std::to_string(++calls), PR_REQUEST,
             controller);
    check(r.input_tokens <= 250, "resume: input_tokens over the budget");
  }
  check(calls > 1, "resume: the request did not need several calls");
  check_pr_answers(r, "resume final");
  check(r.p_probability == full.p_probability,
        "resume final: probabilities differ from the one-call run");

  // --- a complete request starts fresh: answered again from the start
  {
    const DecisionReply again = call(mockIC, "fresh", PR_REQUEST, controller);
    check(again.label == "Ok" && !again.pending.empty(),
          "fresh: a completed request was not started fresh");
  }

  // --- one question larger than the budget
  mockIC.run_test("test_decision: budget 20", set_max_tokens, MAX_TOKENS_20, "",
                  silent_on_trap, controller);
  {
    const DecisionReply e =
        call(mockIC, "over budget", INTENT_ONLY, controller);
    check(e.label == "Err" &&
              e.err_text.find("more than one update call can evaluate in one "
                              "encoder layer (max_tokens_update = 20)") !=
                  std::string::npos,
          "over budget: expected the budget error, got " + e.err_text);
  }

  // --- the answers kept between calls belong to the model that computed them:
  //     the "fresh" call above left a partial tinylaya answer of PR_REQUEST.
  //     Julia-1.5 must answer it itself (tinylaya's answers are near-uniform).
  mockIC.run_test("test_decision: load Julia-1.5", load_model, LOAD_JULIA, "",
                  silent_on_trap, controller);
  mockIC.run_test("test_decision: budget 250 (Julia-1.5)", set_max_tokens,
                  MAX_TOKENS_250, "", silent_on_trap, controller);
  {
    DecisionReply j = call(mockIC, "other model 1", PR_REQUEST, controller);
    for (int i = 0; i < 10 && j.label == "Ok" && !j.pending.empty(); i++) {
      j = call(mockIC, "other model", PR_REQUEST, controller);
    }
    check_pr_answers(j, "other model");
    double p_refund = 0.0;
    for (size_t k = 0; k < j.p_keys.size(); k++) {
      if (j.p_question_ids[k] == "intent" && j.p_keys[k] == "refund") {
        p_refund = j.p_probability[k];
      }
    }
    check(p_refund > 0.5, "other model: intent was not answered by Julia-1.5 "
                          "(stale answers of another model?), p(refund) = " +
                              std::to_string(p_refund));
  }

  // --- a pass over several calls, in windows of encoder layers, gets the
  //     same probabilities as one pass. Julia-1.5 has 22 encoder layers of
  //     n_embd 384, and its intent prompt 87 tokens: a budget of 4 runs one
  //     layer per call (every split point), a budget of 20 five (5 calls).
  const int32_t JULIA_ENC_LAYERS = 22;
  const int32_t JULIA_N_EMBD = 384;
  const int32_t INTENT_TOKENS = 87;
  const uint32_t PASS_MAGIC = 0x7361706c;
  const uint32_t PASS_VERSION = 2;
  const std::string other{"rrkah-fqaaa-aaaaa-aaaaq-cai"}; // a second caller
  mockIC.run_test("test_decision: no budget (windows)", set_max_tokens,
                  MAX_TOKENS_0, "", silent_on_trap, controller);
  const DecisionReply one_pass =
      call(mockIC, "windows: one pass", INTENT_ONLY, controller);
  check(one_pass.label == "Ok" && one_pass.pending.empty() &&
            one_pass.input_tokens == uint64_t(INTENT_TOKENS),
        "windows: one pass not complete: " + one_pass.err_text);
  const DecisionReply one_pass_pr =
      call(mockIC, "windows: one pass (5 questions)", PR_REQUEST, controller);
  check(one_pass_pr.label == "Ok" && one_pass_pr.pending.empty(),
        "windows: one pass of the 5 questions not complete: " +
            one_pass_pr.err_text);
  // the windowed request equals one pass, and leaves no pass file
  auto check_same = [&](const DecisionReply &w, const DecisionReply &ref,
                        const std::string &name, const std::string &principal) {
    check(w.label == "Ok" && w.pending.empty() &&
              w.p_probability == ref.p_probability &&
              w.a_choice == ref.a_choice,
          name + ": the answers differ from one pass " + w.err_text);
    check(count_pass_files(principal) == 0,
          name + ": a pass file was left behind");
  };

  // file store (the default), one layer per call
  mockIC.run_test("test_decision: budget 4 (windows)", set_max_tokens,
                  MAX_TOKENS_4, "", silent_on_trap, controller);
  {
    const DecisionReply first =
        call(mockIC, "windows file 1", INTENT_ONLY, controller);
    check(first.label == "Ok" && first.pending.size() == 1 &&
              first.input_tokens > 0 && first.input_tokens <= 4,
          "windows file 1: expected a partial pass within the budget");
    check(count_pass_files(controller) == 1,
          "windows file 1: expected one pass file");
    int calls = 0;
    const DecisionReply w = call_until_done(mockIC, "windows file", INTENT_ONLY,
                                            controller, 30, calls, 4);
    check(calls == JULIA_ENC_LAYERS - 1,
          "windows file: expected 22 calls, got " + std::to_string(calls + 1));
    check_same(w, one_pass, "windows file", controller);
  }

  mockIC.run_test("test_decision: budget 20 (windows)", set_max_tokens,
                  MAX_TOKENS_20, "", silent_on_trap, controller);
  {
    // several questions: each one's pass runs in windows, in request order
    int calls = 0;
    const DecisionReply w = call_until_done(
        mockIC, "windows 5 questions", PR_REQUEST, controller, 80, calls, 20);
    check(calls > 5, "windows 5 questions: expected windows over many calls");
    check_same(w, one_pass_pr, "windows 5 questions", controller);
  }
  {
    // a scope keeps its pass file in its own directory
    const DecisionReply first =
        call(mockIC, "windows scope 1", INTENT_ONLY_SCOPED, controller);
    check(first.label == "Ok" && first.pending.size() == 1,
          "windows scope 1: expected a partial pass");
    check(count_pass_files(controller, "windows") == 1 &&
              count_pass_files(controller) == 0,
          "windows scope 1: expected the pass file in the scope directory");
    int calls = 0;
    const DecisionReply w = call_until_done(
        mockIC, "windows scope", INTENT_ONLY_SCOPED, controller, 10, calls, 20);
    check_same(w, one_pass, "windows scope", controller);
    check(count_pass_files(controller, "windows") == 0,
          "windows scope: the pass file was not removed");
  }
  {
    // file store, two callers: each continues its own pass
    restore_access_level(1);
    const DecisionReply a1 =
        call(mockIC, "two callers a 1", INTENT_ONLY, controller);
    const DecisionReply b1 =
        call(mockIC, "two callers b 1", INTENT_ONLY, other);
    check(a1.pending.size() == 1 && b1.pending.size() == 1 &&
              count_pass_files(controller) == 1 && count_pass_files(other) == 1,
          "two callers: expected a pass file each");
    int calls = 0;
    const DecisionReply a = call_until_done(mockIC, "two callers a",
                                            INTENT_ONLY, controller, 10, calls);
    check(calls == 4, "two callers a: did not continue its own pass, " +
                          std::to_string(calls) + " more calls");
    check_same(a, one_pass, "two callers a", controller);
    check(count_pass_files(other) == 1,
          "two callers: the other caller's pass file is gone");
    const DecisionReply b =
        call_until_done(mockIC, "two callers b", INTENT_ONLY, other, 10, calls);
    check(calls == 4, "two callers b: did not continue its own pass, " +
                          std::to_string(calls) + " more calls");
    check_same(b, one_pass, "two callers b", other);
    restore_access_level(0);
  }
  {
    // a reload starts the pass over, also of the same model: the model's
    // identity does not cover the weights; --decision-pass-store file is
    // accepted
    const DecisionReply first =
        call(mockIC, "reload file 1", INTENT_ONLY, controller);
    check(first.pending.size() == 1, "reload file 1: expected a partial pass");
    mockIC.run_test("test_decision: reload Julia-1.5 (file store)", load_model,
                    LOAD_JULIA_FILE, "", silent_on_trap, controller);
    int calls = 0;
    const DecisionReply w = call_until_done(mockIC, "reload file", INTENT_ONLY,
                                            controller, 10, calls, 20);
    check(calls == 5, "reload file: expected the pass to start over, " +
                          std::to_string(calls) + " calls");
    check_same(w, one_pass, "reload file", controller);
  }
  {
    // a pass file that is not a valid pass of this question in this load is
    // not used: the pass starts over (5 calls instead of the 4 that continue
    // it). The pass file the canister wrote itself, put back, continues.
    const size_t full = size_t(INTENT_TOKENS) * JULIA_N_EMBD;
    using make_bytes =
        std::function<std::string(uint64_t, const std::string &)>;
    auto bytes = [&](uint32_t magic, uint32_t version, int64_t load_delta,
                     int32_t layer, int32_t n_tokens, int32_t n_embd,
                     uint32_t id_size, const std::string &id,
                     size_t n_floats) -> make_bytes {
      return [=](uint64_t load_id, const std::string &) {
        return pass_bytes(magic, version, load_id + load_delta, layer, n_tokens,
                          n_embd, id_size, id, n_floats);
      };
    };
    const uint32_t M = PASS_MAGIC, V = PASS_VERSION;
    const int32_t T = INTENT_TOKENS, E = JULIA_N_EMBD;
    const std::vector<std::tuple<std::string, make_bytes, int>> cases = {
        {"its own file, put back",
         [](uint64_t, const std::string &own) { return own; }, 4},
        {"not a pass file",
         [](uint64_t, const std::string &) { return "not a pass file"; }, 5},
        {"empty", [](uint64_t, const std::string &) { return ""; }, 5},
        {"another magic", bytes(0x12345678, V, 0, 5, T, E, 6, "intent", full),
         5},
        {"another version", bytes(M, 1, 0, 5, T, E, 6, "intent", full), 5},
        {"another load", bytes(M, V, 1, 5, T, E, 6, "intent", full), 5},
        {"truncated hidden state", bytes(M, V, 0, 5, T, E, 6, "intent", 10), 5},
        {"another question", bytes(M, V, 0, 5, T, E, 6, "urgent", full), 5},
        {"another token count",
         bytes(M, V, 0, 5, T - 1, E, 6, "intent", size_t(T - 1) * E), 5},
        {"another n_embd",
         bytes(M, V, 0, 5, T, 128, 6, "intent", size_t(T) * 128), 5},
        {"layer 0", bytes(M, V, 0, 0, T, E, 6, "intent", full), 5},
        // JULIA_ENC_LAYERS itself is a pass whose head is left
        {"layer past the encoder",
         bytes(M, V, 0, JULIA_ENC_LAYERS + 1, T, E, 6, "intent", full), 5},
        {"negative layer", bytes(M, V, 0, -3, T, E, 6, "intent", full), 5},
        // sizes that would allocate without bound are refused before reading
        {"huge token count", bytes(M, V, 0, 5, 1 << 30, E, 6, "intent", 0), 5},
        {"negative token count", bytes(M, V, 0, 5, -1, E, 6, "intent", 0), 5},
        {"huge id size", bytes(M, V, 0, 5, T, E, 0xffffffffu, "intent", 0), 5},
    };
    for (const auto &[what, make, expected_calls] : cases) {
      const std::string name = "pass file (" + what + ")";
      const DecisionReply first =
          call(mockIC, name + " 1", INTENT_ONLY, controller);
      const auto files = pass_files(controller);
      check(first.pending.size() == 1 && files.size() == 1,
            name + ": expected a partial pass");
      if (files.size() != 1) continue;
      std::string own;
      {
        std::ifstream f(files[0], std::ios::binary);
        own.assign(std::istreambuf_iterator<char>(f), {});
      }
      uint64_t load_id = 0;
      check(own.size() > 16, name + ": the canister wrote no pass file");
      if (own.size() > 16) std::memcpy(&load_id, own.data() + 8, 8);
      std::ofstream(files[0], std::ios::binary | std::ios::trunc)
          << make(load_id, own);
      int calls = 0;
      const DecisionReply w =
          call_until_done(mockIC, name, INTENT_ONLY, controller, 10, calls, 20);
      check(calls == expected_calls,
            name + ": expected " + std::to_string(expected_calls) +
                " more calls, got " + std::to_string(calls));
      check_same(w, one_pass, name, controller);
    }
  }
  {
    // a question id longer than a file name: its pass file holds it, and the
    // pass continues
    std::string long_id_request = INTENT_ONLY;
    const std::string intent_hex = "06696e74656e74"; // "intent"
    std::string long_id_hex = "8827";                // 5000, LEB128
    for (int i = 0; i < 5000; i++)
      long_id_hex += "78"; // "x"
    for (size_t at = long_id_request.find(intent_hex); at != std::string::npos;
         at = long_id_request.find(intent_hex, at + long_id_hex.size())) {
      long_id_request.replace(at, intent_hex.size(), long_id_hex);
    }
    int calls = 0;
    const DecisionReply w = call_until_done(
        mockIC, "long question id", long_id_request, controller, 10, calls, 20);
    check(calls == 5,
          "long question id: expected 5 calls, got " + std::to_string(calls));
    check(w.label == "Ok" && w.pending.empty() &&
              w.p_probability == one_pass.p_probability,
          "long question id: the answers differ from one pass " + w.err_text);
    check(count_pass_files(controller) == 0,
          "long question id: a pass file was left behind");
  }
  {
    // a budget so large that budget x encoder layers does not fit 64 bits:
    // no cap, one call
    mockIC.run_test("test_decision: budget 2^63", set_max_tokens,
                    MAX_TOKENS_2_63, "", silent_on_trap, controller);
    const DecisionReply r =
        call(mockIC, "budget 2^63", INTENT_ONLY, controller);
    check(r.label == "Ok" && r.pending.empty() &&
              r.p_probability == one_pass.p_probability,
          "budget 2^63: expected the whole pass in one call " + r.err_text);
    mockIC.run_test("test_decision: budget 20 (after 2^63)", set_max_tokens,
                    MAX_TOKENS_20, "", silent_on_trap, controller);
  }

  // memory store
  mockIC.run_test("test_decision: load Julia-1.5 (memory store)", load_model,
                  LOAD_JULIA_MEMORY, "", silent_on_trap, controller);
  mockIC.run_test("test_decision: budget 20 (memory store)", set_max_tokens,
                  MAX_TOKENS_20, "", silent_on_trap, controller);
  {
    int calls = 0;
    const DecisionReply w = call_until_done(
        mockIC, "windows memory", INTENT_ONLY, controller, 10, calls, 20);
    check(calls == 5,
          "windows memory: expected 5 calls, got " + std::to_string(calls));
    check_same(w, one_pass, "windows memory", controller);
  }
  {
    const DecisionReply first =
        call(mockIC, "memory no file 1", INTENT_ONLY, controller);
    check(first.pending.size() == 1 && count_pass_files(controller) == 0,
          "memory no file: the memory store wrote a pass file");
    int calls = 0;
    call_until_done(mockIC, "memory no file", INTENT_ONLY, controller, 10,
                    calls);
  }
  {
    int calls = 0;
    const DecisionReply w = call_until_done(
        mockIC, "memory 5 questions", PR_REQUEST, controller, 80, calls, 20);
    check_same(w, one_pass_pr, "memory 5 questions", controller);
  }
  {
    // one slot: a pass of another caller replaces it, and the first caller's
    // pass starts over, with the same answers
    restore_access_level(1);
    const DecisionReply a1 =
        call(mockIC, "memory two callers a 1", INTENT_ONLY, controller);
    const DecisionReply b1 =
        call(mockIC, "memory two callers b 1", INTENT_ONLY, other);
    check(a1.pending.size() == 1 && b1.pending.size() == 1,
          "memory two callers: expected partial passes");
    int calls = 0;
    const DecisionReply a = call_until_done(
        mockIC, "memory two callers a", INTENT_ONLY, controller, 10, calls, 20);
    check(calls == 5, "memory two callers a: expected the pass to start "
                      "over, " +
                          std::to_string(calls) + " more calls");
    check_same(a, one_pass, "memory two callers a", controller);
    const DecisionReply b = call_until_done(mockIC, "memory two callers b",
                                            INTENT_ONLY, other, 10, calls, 20);
    check(calls == 5, "memory two callers b: expected the pass to start "
                      "over, " +
                          std::to_string(calls) + " more calls");
    check_same(b, one_pass, "memory two callers b", other);
    restore_access_level(0);
  }
  {
    // a pass of another request of the same caller replaces it too
    const DecisionReply a1 =
        call(mockIC, "memory two requests a 1", INTENT_ONLY, controller);
    const DecisionReply b1 =
        call(mockIC, "memory two requests b 1", INTENT_ONLY_SCOPED, controller);
    check(a1.pending.size() == 1 && b1.pending.size() == 1,
          "memory two requests: expected partial passes");
    int calls = 0;
    const DecisionReply a = call_until_done(mockIC, "memory two requests a",
                                            INTENT_ONLY, controller, 10, calls);
    check(calls == 5, "memory two requests a: expected the pass to start over");
    check_same(a, one_pass, "memory two requests a", controller);
    const DecisionReply b =
        call_until_done(mockIC, "memory two requests b", INTENT_ONLY_SCOPED,
                        controller, 10, calls);
    check(calls == 5, "memory two requests b: expected the pass to start over");
    check_same(b, one_pass, "memory two requests b", controller);
  }
  {
    // a reload empties the slot: the pass starts over
    const DecisionReply first =
        call(mockIC, "memory reload 1", INTENT_ONLY, controller);
    check(first.pending.size() == 1,
          "memory reload 1: expected a partial pass");
    mockIC.run_test("test_decision: reload Julia-1.5 (memory store)",
                    load_model, LOAD_JULIA_MEMORY, "", silent_on_trap,
                    controller);
    int calls = 0;
    const DecisionReply w = call_until_done(mockIC, "memory reload",
                                            INTENT_ONLY, controller, 10, calls);
    check(calls == 5, "memory reload: expected the pass to start over, " +
                          std::to_string(calls) + " calls");
    check_same(w, one_pass, "memory reload", controller);
  }
  {
    // run_decision_full: the same answers, and a question's tokens counted
    // once over its steps
    const DecisionReply f = call(mockIC, "windows full", INTENT_ONLY,
                                 controller, run_decision_full);
    check_same(f, one_pass, "windows full", controller);
    check(f.input_tokens == one_pass.input_tokens,
          "windows full: input_tokens " + std::to_string(f.input_tokens) +
              " != " + std::to_string(one_pass.input_tokens));
    const DecisionReply f5 = call(mockIC, "windows full 5 questions",
                                  PR_REQUEST, controller, run_decision_full);
    check_same(f5, one_pass_pr, "windows full 5 questions", controller);
    check(f5.input_tokens == one_pass_pr.input_tokens,
          "windows full 5 questions: input_tokens " +
              std::to_string(f5.input_tokens) +
              " != " + std::to_string(one_pass_pr.input_tokens));
  }

  // --- --decision-pass-store takes file or memory: anything else is a
  //     BadRequest, and the loaded model stays
  {
    const std::string hex_text = "6d7573742062652066696c65206f72206d656d6f7279";
    for (const auto &[what, load] :
         std::vector<std::pair<std::string, std::string>>{
             {"bogus", LOAD_TINYLAYA_BAD_STORE},
             {"no value", LOAD_JULIA_NO_STORE_VALUE}}) {
      std::string out;
      mockIC.run_test("test_decision: load with a bad pass store (" + what +
                          ")",
                      load_model, load, "", silent_on_trap, controller, &out);
      check(out.find(hex_text) != std::string::npos,
            "bad pass store (" + what + "): expected 'must be file or memory'");
    }
    const DecisionReply r =
        call(mockIC, "after a bad pass store", INTENT_ONLY, controller);
    check(r.label == "Ok", "after a bad pass store: Julia-1.5 is not loaded");
    int calls = 0;
    call_until_done(mockIC, "after a bad pass store", INTENT_ONLY, controller,
                    10, calls);
  }
  {
    std::error_code ec;
    std::filesystem::remove(".canister_cache/" + controller +
                                "/sessions/windows",
                            ec); // empty by now
  }

  // --- leave no partial answers behind (native runs share .canister_cache):
  //     complete tinylaya's partial PR_REQUEST, which removes its file
  mockIC.run_test("test_decision: reload tinylaya", load_model, LOAD_TINYLAYA,
                  "", silent_on_trap, controller);
  mockIC.run_test("test_decision: reset budget", set_max_tokens, MAX_TOKENS_0,
                  "", silent_on_trap, controller);
  {
    const DecisionReply done = call(mockIC, "cleanup", PR_REQUEST, controller);
    check(done.label == "Ok" && done.pending.empty(), "cleanup: not complete");
  }

  if (g_failures > 0) {
    std::cout << "test_decision: " << g_failures << " check(s) failed"
              << std::endl;
    std::exit(1);
  }
}

// Kev-0.8B (decision type kev): the state is ingested over calls into a stored
// state per principal, and questions are answered from it. Skipped when the
// model is not downloaded (see the README of Kev-0.8B).
void test_decision_kev(MockIC &mockIC) {
  const std::string model = "models/ggml-org/Kev-0.8B-GGUF/Kev-0.8B-Q8_0.gguf";
  if (!std::filesystem::exists(model)) {
    std::cout << "SKIP - test_decision_kev: " << model << " not found"
              << std::endl;
    return;
  }
  std::string controller{MOCKIC_CONTROLLER};
  bool silent_on_trap = true;

  const std::string KEV_REQUEST =
      "4449444c076c0391ecada008018dcddc9e0b02dee6f8ff0d056b02c8dc858a0371cdf1cbbe03"
      "716d036c03dbb70171d4c2a7b80404a5adfee906716b03d8b1a8c8047fd2e6e5c6077fe1febe"
      "850c7f6d066c039f93c60271fc91f4f8057194a5a3a60b71010001910148692c2049206f7264"
      "6572656420612070616972206f662072756e6e696e672073686f657320286f72646572203838"
      "323133292074656e20646179732061676f2e2054686520747261636b696e6720706167652068"
      "6173207361696420276c6162656c2063726561746564272073696e6365207468652033726420"
      "616e64206e6f7468696e6720686173206d6f7665642e0206696e74656e740207496e74656e74"
      "3f06757267656e740007557267656e743f0606726566756e640006696e74656e740663616e63"
      "656c0006696e74656e7405747261636b0006696e74656e74056f746865720006696e74656e74"
      "047472756506757267656e7406757267656e740566616c73650863616e207761697406757267"
      "656e74";
  const std::string KEV_GROWN_STATE =
      "4449444c076c0391ecada008018dcddc9e0b02dee6f8ff0d056b02c8dc858a0371cdf1cbbe03"
      "716d036c03dbb70171d4c2a7b80404a5adfee906716b03d8b1a8c8047fd2e6e5c6077fe1febe"
      "850c7f6d066c039f93c60271fc91f4f8057194a5a3a60b71010001c10148692c2049206f7264"
      "6572656420612070616972206f662072756e6e696e672073686f657320286f72646572203838"
      "323133292074656e20646179732061676f2e2054686520747261636b696e6720706167652068"
      "6173207361696420276c6162656c2063726561746564272073696e6365207468652033726420"
      "616e64206e6f7468696e6720686173206d6f7665642e0a5570646174653a2074686520706172"
      "63656c206172726976656420746f6461792c20616c6c20676f6f64206e6f772e0106696e7465"
      "6e740207496e74656e743f0406726566756e640006696e74656e740663616e63656c0006696e"
      "74656e7405747261636b0006696e74656e74056f746865720006696e74656e74";
  const std::string KEV_INTENT_ONLY =
      "4449444c076c0391ecada008018dcddc9e0b02dee6f8ff0d056b02c8dc858a0371cdf1cbbe03"
      "716d036c03dbb70171d4c2a7b80404a5adfee906716b03d8b1a8c8047fd2e6e5c6077fe1febe"
      "850c7f6d066c039f93c60271fc91f4f8057194a5a3a60b71010001910148692c2049206f7264"
      "6572656420612070616972206f662072756e6e696e672073686f657320286f72646572203838"
      "323133292074656e20646179732061676f2e2054686520747261636b696e6720706167652068"
      "6173207361696420276c6162656c2063726561746564272073696e6365207468652033726420"
      "616e64206e6f7468696e6720686173206d6f7665642e0106696e74656e740207496e74656e74"
      "3f0406726566756e640006696e74656e740663616e63656c0006696e74656e7405747261636b"
      "0006696e74656e74056f746865720006696e74656e74";
  const std::string LOAD_KEV =
      "4449444c026c01dd9ad28304016d71010009072d2d6d6f64656c306d6f64656c732f67676d6c"
      "2d6f72672f4b65762d302e38422d474755462f4b65762d302e38422d51385f302e676775660b"
      "2d2d6e6f2d7761726d7570022d630438313932022d62023332032d7562023332";
  const std::string LOAD_KEV_CTX_4096 =
      "4449444c026c01dd9ad28304016d71010009072d2d6d6f64656c306d6f64656c732f67676d6c"
      "2d6f72672f4b65762d302e38422d474755462f4b65762d302e38422d51385f302e676775660b"
      "2d2d6e6f2d7761726d7570022d630434303936022d62023332032d7562023332";
  const std::string LOAD_KEV_CTX_256 =
      "4449444c026c01dd9ad28304016d71010009072d2d6d6f64656c306d6f64656c732f67676d6c"
      "2d6f72672f4b65762d302e38422d474755462f4b65762d302e38422d51385f302e676775660b"
      "2d2d6e6f2d7761726d7570022d6303323536022d62023332032d7562023332";
  const std::string KEV_LONG_STATE =
      "4449444c076c0391ecada008018dcddc9e0b02dee6f8ff0d056b02c8dc858a0371cdf1cbbe03"
      "716d036c03dbb70171d4c2a7b80404a5adfee906716b03d8b1a8c8047fd2e6e5c6077fe1febe"
      "850c7f6d066c039f93c60271fc91f4f8057194a5a3a60b71010001c70a48692c2049206f7264"
      "6572656420612070616972206f662072756e6e696e672073686f657320286f72646572203838"
      "323133292074656e20646179732061676f2e2054686520747261636b696e6720706167652068"
      "6173207361696420276c6162656c2063726561746564272073696e6365207468652033726420"
      "616e64206e6f7468696e6720686173206d6f7665642e2049206e656564207468656d20666f72"
      "20612072616365206f6e2053617475726461792e2043616e20796f752074656c6c206d652077"
      "68657265207468652070617263656c2061637475616c6c792069732c206f722073686f756c64"
      "2049206a7573742063616e63656c20616e642062757920736f6d65776865726520656c73653f"
      "20486f6e6573746c79206120626974206469736170706f696e7465642c207468697320697320"
      "6d79207468697264206f72646572207769746820796f752e2048692c2049206f726465726564"
      "20612070616972206f662072756e6e696e672073686f657320286f7264657220383832313329"
      "2074656e20646179732061676f2e2054686520747261636b696e672070616765206861732073"
      "61696420276c6162656c2063726561746564272073696e6365207468652033726420616e6420"
      "6e6f7468696e6720686173206d6f7665642e2049206e656564207468656d20666f7220612072"
      "616365206f6e2053617475726461792e2043616e20796f752074656c6c206d65207768657265"
      "207468652070617263656c2061637475616c6c792069732c206f722073686f756c642049206a"
      "7573742063616e63656c20616e642062757920736f6d65776865726520656c73653f20486f6e"
      "6573746c79206120626974206469736170706f696e7465642c2074686973206973206d792074"
      "68697264206f72646572207769746820796f752e2048692c2049206f72646572656420612070"
      "616972206f662072756e6e696e672073686f657320286f72646572203838323133292074656e"
      "20646179732061676f2e2054686520747261636b696e67207061676520686173207361696420"
      "276c6162656c2063726561746564272073696e6365207468652033726420616e64206e6f7468"
      "696e6720686173206d6f7665642e2049206e656564207468656d20666f722061207261636520"
      "6f6e2053617475726461792e2043616e20796f752074656c6c206d6520776865726520746865"
      "2070617263656c2061637475616c6c792069732c206f722073686f756c642049206a75737420"
      "63616e63656c20616e642062757920736f6d65776865726520656c73653f20486f6e6573746c"
      "79206120626974206469736170706f696e7465642c2074686973206973206d79207468697264"
      "206f72646572207769746820796f752e2048692c2049206f7264657265642061207061697220"
      "6f662072756e6e696e672073686f657320286f72646572203838323133292074656e20646179"
      "732061676f2e2054686520747261636b696e67207061676520686173207361696420276c6162"
      "656c2063726561746564272073696e6365207468652033726420616e64206e6f7468696e6720"
      "686173206d6f7665642e2049206e656564207468656d20666f7220612072616365206f6e2053"
      "617475726461792e2043616e20796f752074656c6c206d652077686572652074686520706172"
      "63656c2061637475616c6c792069732c206f722073686f756c642049206a7573742063616e63"
      "656c20616e642062757920736f6d65776865726520656c73653f20486f6e6573746c79206120"
      "626974206469736170706f696e7465642c2074686973206973206d79207468697264206f7264"
      "6572207769746820796f752e0106696e74656e740207496e74656e743f0406726566756e6400"
      "06696e74656e740663616e63656c0006696e74656e7405747261636b0006696e74656e74056f"
      "746865720006696e74656e74";
  const std::string LOAD_KEV_PARALLEL_2 =
      "4449444c026c01dd9ad28304016d7101000b072d2d6d6f64656c306d6f64656c732f67676d6c"
      "2d6f72672f4b65762d302e38422d474755462f4b65762d302e38422d51385f302e676775660b"
      "2d2d6e6f2d7761726d7570022d630438313932022d62023332032d7562023332032d6e700132";
  const std::string MAX_TOKENS_24 =
      "4449444c016c02deb5daad0478f3a29d8e0778010018000000000000001800000000000000";
  const std::string MAX_TOKENS_10 =
      "4449444c016c02deb5daad0478f3a29d8e077801000a000000000000000a00000000000000";
  const std::string KEV_SMALL_STATE_1 =
      "4449444c076c0391ecada008018dcddc9e0b02dee6f8ff0d056b02c8dc858a0371cdf1cbbe03"
      "716d036c03dbb70171d4c2a7b80404a5adfee906716b03d8b1a8c8047fd2e6e5c6077fe1febe"
      "850c7f6d066c039f93c60271fc91f4f8057194a5a3a60b71010001154f7264657220313a2077"
      "686572652069732069743f0106696e74656e740207496e74656e743f0406726566756e640006"
      "696e74656e740663616e63656c0006696e74656e7405747261636b0006696e74656e74056f74"
      "6865720006696e74656e74";
  const std::string MAX_TOKENS_0 =
      "4449444c016c02deb5daad0478f3a29d8e0778010000000000000000000000000000000000";

  remove_stored_states(controller);
  mockIC.run_test("test_decision_kev: load Kev-0.8B", load_model, LOAD_KEV, "",
                  silent_on_trap, controller);

  // --- the whole request in one call: the reference. The state is ingested
  //     in steps of 8 tokens. A short state and two questions keep this test
  //     fast on the CI's x86 runner.
  mockIC.run_test("test_decision_kev: no budget", set_max_tokens, MAX_TOKENS_0,
                  "", silent_on_trap, controller);
  const DecisionReply full =
      call(mockIC, "kev one call", KEV_REQUEST, controller);
  check(full.label == "Ok" && full.pending.empty() && full.a_ids.size() == 2,
        "kev one call: not complete: " + full.err_text);
  check(full.state_tokens.has_value() && *full.state_tokens > 24 &&
            full.state_tokens_remaining == std::optional<uint64_t>{0},
        "kev one call: state progress");
  const uint64_t n_state = full.state_tokens.value_or(0);
  check(stored_states(controller).size() == 1,
        "kev one call: expected one stored state");

  // --- the same request over several calls, from scratch: the state is
  //     ingested 24 tokens per call (the same 8-token steps as above), then
  //     one question per call. The answers must be identical.
  remove_stored_states(controller);
  mockIC.run_test("test_decision_kev: budget 24", set_max_tokens, MAX_TOKENS_24,
                  "", silent_on_trap, controller);
  const std::vector<DecisionReply> resume =
      call_all(mockIC, "kev resume", KEV_REQUEST, controller);
  const DecisionReply &last = resume.back();
  check(last.label == "Ok" && last.pending.empty(),
        "kev resume: not complete: " + last.err_text);
  check(resume.size() >= 2 + 2, "kev resume: expected >= 2 ingestion calls "
                                "and one call per question");
  uint64_t remaining_before = n_state + 1;
  for (const auto &r : resume) {
    check(r.input_tokens > 0 && r.input_tokens <= 24,
          "kev resume: input_tokens not within the budget");
    const uint64_t remaining = r.state_tokens_remaining.value_or(n_state + 1);
    check(remaining < remaining_before || remaining == 0,
          "kev resume: state_tokens_remaining does not decrease");
    remaining_before = remaining;
  }
  check(last.p_probability == full.p_probability,
        "kev resume: probabilities differ from the one-call run");
  check(last.a_choice == full.a_choice, "kev resume: choices differ");

  // --- the same request in ONE run_decision_full call, from scratch: it
  //     yields to itself between the steps of 24 tokens
  remove_stored_states(controller);
  {
    const DecisionReply r =
        call(mockIC, "kev full", KEV_REQUEST, controller, run_decision_full);
    check(r.label == "Ok" && r.pending.empty() && r.a_ids.size() == 2,
          "kev full: not complete: " + r.err_text);
    check(r.state_tokens == full.state_tokens &&
              r.state_tokens_remaining == std::optional<uint64_t>{0},
          "kev full: state progress");
    check(r.p_probability == full.p_probability,
          "kev full: probabilities differ from the one-call run");
    check(r.a_choice == full.a_choice, "kev full: choices differ");
  }

  // --- the model must not change while a run_decision_full is suspended
  //     between its steps
  remove_stored_states(controller);
  {
    mockIC.set_auto_drain(false);
    MockIC::CallHandle full_call = mockIC.start_call(
        "kev full held", run_decision_full, KEV_REQUEST, controller);
    check(mockIC.pending_calls() == 1, "kev full held: yielded");
    MockIC::CallHandle reload = mockIC.start_call(
        "kev full held: load_model", load_model, LOAD_KEV, controller);
    check(mockIC.call_done(reload) &&
              status_of(mockIC.reply_hex(reload)) == 409,
          "load_model while a run_decision_full is running gets 409");
    mockIC.drain();
    mockIC.set_auto_drain(true);
    check(mockIC.call_done(full_call) && !mockIC.was_rejected(full_call),
          "kev full held: completes");
  }

  // --- a stopping canister: run_decision_full replies with the answers so far
  //     and the rest pending; run_decision then completes the request
  remove_stored_states(controller);
  {
    mockIC.set_auto_drain(false);
    MockIC::CallHandle stopped = mockIC.start_call(
        "kev full stopped", run_decision_full, KEV_REQUEST, controller);
    check(mockIC.pending_calls() == 1, "kev full stopped: yielded");
    mockIC.set_canister_status(MOCKIC_CANISTER_STATUS_STOPPING);
    mockIC.drain();
    mockIC.set_canister_status(MOCKIC_CANISTER_STATUS_RUNNING);
    mockIC.set_auto_drain(true);
    check(mockIC.call_done(stopped) && !mockIC.was_rejected(stopped),
          "kev full stopped: a stopping canister replies");
    const DecisionReply r = decode_reply(mockIC.reply_hex(stopped));
    check(r.label == "Ok" && !r.pending.empty(),
          "kev full stopped: the rest of the request is pending");
    DecisionReply last = r;
    for (int i = 0; i < 20 && !last.pending.empty(); ++i)
      last = call(mockIC, "kev full stopped: resume", KEV_REQUEST, controller);
    check(last.pending.empty() && last.p_probability == full.p_probability &&
              last.a_choice == full.a_choice,
          "kev full stopped: run_decision completes it, with the same answers");
  }

  // --- a new request about the stored state: only the question is decoded,
  //     and the stored state is not modified
  const std::vector<std::filesystem::path> states = stored_states(controller);
  check(states.size() == 1, "kev reuse: expected one stored state");
  const std::string stored = states.empty() ? "" : read_file(states[0]);
  {
    const DecisionReply r =
        call(mockIC, "kev reuse", KEV_INTENT_ONLY, controller);
    check(r.label == "Ok" && r.pending.empty() && r.a_ids.size() == 1,
          "kev reuse: not answered in one call: " + r.err_text);
    check(r.input_tokens > 0 && r.input_tokens <= 24 &&
              r.state_tokens_remaining == std::optional<uint64_t>{0},
          "kev reuse: the state was ingested again");
    check(r.a_choice.size() == 1 && r.a_choice[0] == full.a_choice[0],
          "kev reuse: intent differs from the full request");
  }
  check(!states.empty() && read_file(states[0]) == stored,
        "kev reuse: answering a question modified the stored state");

  // --- a stored state that is not stamped by this build is discarded
  if (!states.empty()) {
    std::ofstream(states[0].string() + ".icppfmt", std::ios::trunc)
        << "not this build\n";
    const DecisionReply r =
        call(mockIC, "kev stale stamp", KEV_INTENT_ONLY, controller);
    check(r.label == "Ok" && r.state_tokens_remaining.value_or(0) > 0,
          "kev stale stamp: the stale state was used: " + r.err_text);
    call_all(mockIC, "kev stale stamp done", KEV_INTENT_ONLY, controller);
  }

  // --- a state file holding another state (e.g. copied) is discarded: the
  //     stored state of the request above is copied over the one of a short,
  //     unrelated state, which must still get its own answer
  if (!states.empty()) {
    const DecisionReply clean =
        call_all(mockIC, "kev small state", KEV_SMALL_STATE_1, controller)
            .back();
    check(clean.label == "Ok" && clean.pending.empty(),
          "kev small state: not answered: " + clean.err_text);
    for (const auto &other : stored_states(controller)) {
      if (other == states[0]) {
        continue;
      }
      const auto overwrite = std::filesystem::copy_options::overwrite_existing;
      std::error_code ec;
      std::filesystem::copy_file(states[0], other, overwrite, ec);
      std::filesystem::copy_file(states[0].string() + ".icppfmt",
                                 other.string() + ".icppfmt", overwrite, ec);
    }
    const DecisionReply again =
        call_all(mockIC, "kev foreign file", KEV_SMALL_STATE_1, controller)
            .back();
    check(again.label == "Ok" && again.p_probability == clean.p_probability,
          "kev foreign file: the foreign state was used: " + again.err_text);
  }

  // --- validation
  mockIC.run_test("test_decision_kev: budget 10", set_max_tokens, MAX_TOKENS_10,
                  "", silent_on_trap, controller);
  {
    const DecisionReply e =
        call(mockIC, "kev question over budget", KEV_INTENT_ONLY, controller);
    check(e.label == "Err" &&
              e.err_text.find("more than one update call can evaluate "
                              "(max_tokens_update = 10)") != std::string::npos,
          "kev question over budget: got " + e.err_text);
  }
  mockIC.run_test("test_decision_kev: no budget again", set_max_tokens,
                  MAX_TOKENS_0, "", silent_on_trap, controller);
  mockIC.run_test("test_decision_kev: load with -c 256", load_model,
                  LOAD_KEV_CTX_256, "", silent_on_trap, controller);
  {
    const DecisionReply e =
        call(mockIC, "kev state over ctx", KEV_LONG_STATE, controller);
    check(e.label == "Err" &&
              e.err_text.find("--ctx-size") != std::string::npos,
          "kev state over ctx: got " + e.err_text);
  }
  mockIC.run_test("test_decision_kev: load with -np 2", load_model,
                  LOAD_KEV_PARALLEL_2, "", silent_on_trap, controller);
  {
    const DecisionReply e =
        call(mockIC, "kev two sequences", KEV_INTENT_ONLY, controller);
    check(e.label == "Err" &&
              e.err_text.find("one sequence") != std::string::npos,
          "kev two sequences: got " + e.err_text);
  }

  // --- a context batch below the 8-token ingest step: an Err, no abort. The
  //     question prompt must fit the batch, and is checked before the state
  //     is ingested
  // '(record { args = vec {"--model"; <Kev-0.8B>; "--no-warmup"; "-c"; "8192";
  //   "-b"; "4"; "-ub"; "4"} })'
  mockIC.run_test(
      "test_decision_kev: load with -b 4", load_model,
      "4449444c026c01dd9ad28304016d71010009072d2d6d6f64656c306d6f64656c732f67676d6c"
      "2d6f72672f4b65762d302e38422d474755462f4b65762d302e38422d51385f302e676775660b"
      "2d2d6e6f2d7761726d7570022d630438313932022d620134032d75620134",
      "", silent_on_trap, controller);
  {
    const DecisionReply e =
        call(mockIC, "kev batch below the step", KEV_LONG_STATE, controller);
    check(e.label == "Err" &&
              e.err_text.find("more than the loaded --ubatch-size") !=
                  std::string::npos,
          "kev batch below the step: got " + e.label + " " + e.err_text);
  }

  // --- another context layout (-c 4096) does not use the stored state
  mockIC.run_test("test_decision_kev: load with -c 4096", load_model,
                  LOAD_KEV_CTX_4096, "", silent_on_trap, controller);
  mockIC.run_test("test_decision_kev: budget 24 again", set_max_tokens,
                  MAX_TOKENS_24, "", silent_on_trap, controller);
  {
    const DecisionReply r =
        call(mockIC, "kev other layout", KEV_INTENT_ONLY, controller);
    check(r.label == "Ok" && r.state_tokens_remaining.value_or(0) > 0,
          "kev other layout: the state of another layout was used: " +
              r.err_text);
  }

  // --- a grown state (new data appended) continues from the stored state it
  //     starts with: only the new tokens are ingested, and the answer is the
  //     one of the grown state ingested from scratch (up to float noise: the
  //     steps around the old end differ)
  remove_stored_states(controller);
  {
    const std::vector<DecisionReply> first =
        call_all(mockIC, "kev state to grow", KEV_INTENT_ONLY, controller);
    check(first.back().label == "Ok" && first.back().pending.empty(),
          "kev state to grow: not answered: " + first.back().err_text);
    const std::vector<DecisionReply> grown =
        call_all(mockIC, "kev grown state", KEV_GROWN_STATE, controller);
    uint64_t n_evaluated = 0;
    for (const auto &r : grown) {
      n_evaluated += r.input_tokens;
    }
    const DecisionReply &g = grown.back();
    check(g.label == "Ok" && g.pending.empty(),
          "kev grown state: not answered: " + g.err_text);
    check(g.state_tokens.value_or(0) > first.back().state_tokens.value_or(0) &&
              n_evaluated < g.state_tokens.value_or(0),
          "kev grown state: the whole state was ingested again (" +
              std::to_string(n_evaluated) + " tokens evaluated)");
    remove_stored_states(controller);
    const std::vector<DecisionReply> scratch = call_all(
        mockIC, "kev grown state from scratch", KEV_GROWN_STATE, controller);
    const DecisionReply &f = scratch.back();
    check(f.label == "Ok" && f.a_choice == g.a_choice &&
              f.p_probability.size() == g.p_probability.size(),
          "kev grown state: the answer differs from a from-scratch run");
    for (size_t k = 0; k < f.p_probability.size() && k < g.p_probability.size();
         k++) {
      check(std::fabs(f.p_probability[k] - g.p_probability[k]) < 0.01,
            "kev grown state: probability differs from a from-scratch run");
    }
  }

  // --- a principal keeps at most 8 stored states: 8 older ones (dummy files;
  //     eviction only looks at names and mtimes), then one real one
  remove_stored_states(controller);
  {
    const std::string dir = ".canister_cache/" + controller + "/sessions";
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    const auto now = std::filesystem::file_time_type::clock::now();
    for (int i = 0; i < 8; i++) {
      const std::string dummy =
          dir + "/decision-state-dummy" + std::to_string(i) + ".session";
      std::ofstream(dummy) << "not a session file";
      std::filesystem::last_write_time(dummy, now - std::chrono::hours(8 - i),
                                       ec);
      check(!ec, "kev ninth state: could not set the mtime of " + dummy);
    }
  }
  mockIC.run_test("test_decision_kev: no budget (states)", set_max_tokens,
                  MAX_TOKENS_0, "", silent_on_trap, controller);
  {
    const DecisionReply r =
        call(mockIC, "kev ninth state", KEV_SMALL_STATE_1, controller);
    check(r.label == "Ok" && r.pending.empty(),
          "kev ninth state: not answered: " + r.err_text);
    const std::vector<std::filesystem::path> kept = stored_states(controller);
    bool oldest_kept = false;
    for (const auto &path : kept) {
      oldest_kept |= path.filename() == "decision-state-dummy0.session";
    }
    check(kept.size() == 8 && !oldest_kept,
          "kev ninth state: expected the oldest of 9 stored states removed, "
          "got " +
              std::to_string(kept.size()) + " stored states");
  }

  // --- max_decision_states_per_scope sets that cap; 0 means no limit. The
  //     real state is removed first, so that each call stores it again
  {
    const auto remove_real_state = [&]() {
      for (const auto &path : stored_states(controller)) {
        if (path.filename().string().find("dummy") == std::string::npos) {
          std::error_code ec;
          std::filesystem::remove(path, ec);
          std::filesystem::remove(path.string() + ".icppfmt", ec);
        }
      }
    };
    const uint64_t per_scope = g_max_decision_states_per_scope;
    g_max_decision_states_per_scope = 3;
    remove_real_state();
    const DecisionReply r =
        call(mockIC, "kev per-scope cap 3", KEV_SMALL_STATE_1, controller);
    check(r.label == "Ok" && r.pending.empty(),
          "kev per-scope cap 3: not answered: " + r.err_text);
    std::set<std::string> kept;
    for (const auto &path : stored_states(controller)) {
      kept.insert(path.filename().string());
    }
    check(kept.size() == 3 && kept.count("decision-state-dummy6.session") &&
              kept.count("decision-state-dummy7.session"),
          "kev per-scope cap 3: expected the 2 youngest dummies and the new "
          "state, got " +
              std::to_string(kept.size()) + " stored states");

    g_max_decision_states_per_scope = 0;
    for (int i = 0; i < 10; i++) {
      dummy_state(".canister_cache/" + controller + "/sessions",
                  "dummy-nolimit" + std::to_string(i), std::chrono::hours(20));
    }
    remove_real_state();
    const DecisionReply u =
        call(mockIC, "kev per-scope no limit", KEV_SMALL_STATE_1, controller);
    check(u.label == "Ok" && u.pending.empty(),
          "kev per-scope no limit: not answered: " + u.err_text);
    check(stored_states(controller).size() == 13,
          "kev per-scope no limit: expected 13 stored states, got " +
              std::to_string(stored_states(controller).size()));

    // a cap above 2^32 keeps them all too (wasm32 must not narrow it first)
    g_max_decision_states_per_scope = 4294967297ULL;
    remove_real_state();
    const DecisionReply w =
        call(mockIC, "kev per-scope cap 2^32+1", KEV_SMALL_STATE_1, controller);
    check(w.label == "Ok" && w.pending.empty(),
          "kev per-scope cap 2^32+1: not answered: " + w.err_text);
    check(stored_states(controller).size() == 13,
          "kev per-scope cap 2^32+1: expected 13 stored states, got " +
              std::to_string(stored_states(controller).size()));
    g_max_decision_states_per_scope = per_scope;
  }

  // --- scopes: a caller (e.g. a gateway) keeps a separate set of stored
  //     states per scope, each with its own cap of 8
  const std::string KEV_SCOPE_A =
      "4449444c086c0494e3e5c6070191ecada008028dcddc9e0b03dee6f8ff0d066e716b02c8dc85"
      "8a0371cdf1cbbe03716d046c03dbb70171d4c2a7b80405a5adfee906716b03d8b1a8c8047fd2"
      "e6e5c6077fe1febe850c7f6d076c039f93c60271fc91f4f8057194a5a3a60b71010001077363"
      "6f70652d6101154f7264657220313a2077686572652069732069743f0106696e74656e740207"
      "496e74656e743f0406726566756e640006696e74656e740663616e63656c0006696e74656e74"
      "05747261636b0006696e74656e74056f746865720006696e74656e74";
  const std::string KEV_SCOPE_B =
      "4449444c086c0494e3e5c6070191ecada008028dcddc9e0b03dee6f8ff0d066e716b02c8dc85"
      "8a0371cdf1cbbe03716d046c03dbb70171d4c2a7b80405a5adfee906716b03d8b1a8c8047fd2"
      "e6e5c6077fe1febe850c7f6d076c039f93c60271fc91f4f8057194a5a3a60b71010001077363"
      "6f70652d6201154f7264657220313a2077686572652069732069743f0106696e74656e740207"
      "496e74656e743f0406726566756e640006696e74656e740663616e63656c0006696e74656e74"
      "05747261636b0006696e74656e74056f746865720006696e74656e74";
  const std::string KEV_SCOPE_BAD =
      "4449444c086c0494e3e5c6070191ecada008028dcddc9e0b03dee6f8ff0d066e716b02c8dc85"
      "8a0371cdf1cbbe03716d046c03dbb70171d4c2a7b80405a5adfee906716b03d8b1a8c8047fd2"
      "e6e5c6077fe1febe850c7f6d076c039f93c60271fc91f4f8057194a5a3a60b71010001042e2e"
      "2f7801154f7264657220313a2077686572652069732069743f0106696e74656e740207496e74"
      "656e743f0406726566756e640006696e74656e740663616e63656c0006696e74656e74057472"
      "61636b0006696e74656e74056f746865720006696e74656e74";
  const std::string sessions = ".canister_cache/" + controller + "/sessions";
  remove_stored_states(controller);
  for (const std::string scope : {"scope-a", "scope-b", "scope-c"}) {
    remove_stored_states(controller, scope);
  }
  expect_error(mockIC, "kev invalid scope", KEV_SCOPE_BAD, controller,
               "scope: '../x' must be 1-63 characters of a-z, 0-9 and -");
  for (int i = 0; i < 8; i++) {
    dummy_state(sessions + "/scope-a", "dummy" + std::to_string(i),
                std::chrono::hours(8 - i));
  }
  std::string state_key;
  {
    const DecisionReply a =
        call_all(mockIC, "kev scope a", KEV_SCOPE_A, controller).back();
    check(a.label == "Ok" && a.pending.empty(),
          "kev scope a: not answered: " + a.err_text);
    check(a.state_key.has_value() && !a.instructions.has_value(),
          "kev scope a: expected a state_key and no instructions natively");
    state_key = a.state_key.value_or("");
    const auto kept = stored_states(controller, "scope-a");
    bool oldest_kept = false;
    for (const auto &path : kept) {
      oldest_kept |= path.filename() == "decision-state-dummy0.session";
    }
    check(kept.size() == 8 && !oldest_kept,
          "kev scope a: expected the oldest of 9 states in the scope removed");
    const DecisionReply b =
        call_all(mockIC, "kev scope b", KEV_SCOPE_B, controller).back();
    check(b.label == "Ok" && b.state_key == a.state_key &&
              b.p_probability == a.p_probability,
          "kev scope b: expected the same state and answer as scope a");
    check(stored_states(controller, "scope-b").size() == 1,
          "kev scope b: expected one stored state in scope-b");
    remove_stored_states(controller, "scope-a");
  }

  // --- pins: kept by the cleanup timer until unpinned
  check(status_call(mockIC, "pin unknown", pin_decision_state,
                    pin_arg("scope-a", "abc", UINT64_MAX),
                    controller) == "no stored state abc in scope scope-a",
        "kev pin: an unknown state was pinned");
  check(status_call(mockIC, "pin bad scope", pin_decision_state,
                    pin_arg("Scope-A", state_key, UINT64_MAX), controller)
                .find("must be 1-63 characters") != std::string::npos,
        "kev pin: an invalid scope was accepted");
  check(status_call(mockIC, "pin unknown without scope", pin_decision_state,
                    pin_arg("", "abc", UINT64_MAX),
                    controller) == "no stored state abc",
        "kev pin: an unknown state without a scope was pinned");
  check(status_call(mockIC, "remove no scope", remove_decision_scope,
                    CandidTypeText{""}, controller)
                .find("must be 1-63 characters") != std::string::npos,
        "kev remove scope: an empty scope was accepted");
  check(status_call(mockIC, "pin bad key", pin_decision_state,
                    pin_arg("scope-b", "../x", UINT64_MAX),
                    controller) == "state_key: '../x' is not a state key",
        "kev pin: an invalid state_key was accepted");
  check(status_call(mockIC, "pin", pin_decision_state,
                    pin_arg("scope-b", state_key, UINT64_MAX),
                    controller) == "Ok",
        "kev pin: failed");
  const uint64_t ttl_ns = g_cleanup_ttl_ns;
  g_cleanup_ttl_ns = 0;
  run_cache_cleanup_body();
  check(stored_states(controller, "scope-b").size() == 1 &&
            std::filesystem::exists(
                stored_states(controller, "scope-b")[0].string() + ".icppfmt"),
        "kev pin: the cleanup removed a pinned state");
  check(status_call(mockIC, "unpin", unpin_decision_state,
                    unpin_arg("scope-b", state_key), controller) == "Ok",
        "kev unpin: failed");
  run_cache_cleanup_body();
  check(stored_states(controller, "scope-b").empty(),
        "kev unpin: the cleanup kept an unpinned state");
  g_cleanup_ttl_ns = ttl_ns;

  // --- the canister keeps at most max_decision_states over all principals
  //     and scopes; pinned states do not count
  {
    const DecisionReply b =
        call_all(mockIC, "kev pinned state", KEV_SCOPE_B, controller).back();
    check(b.label == "Ok" &&
              status_call(mockIC, "pin again", pin_decision_state,
                          pin_arg("scope-b", state_key, UINT64_MAX),
                          controller) == "Ok",
          "kev global cap: could not store and pin a state");
    dummy_state(".canister_cache/other-principal/sessions", "old1",
                std::chrono::hours(3));
    dummy_state(sessions + "/scope-c", "old2", std::chrono::hours(2));
    const uint64_t max_states = g_max_decision_states;
    g_max_decision_states = 2;
    const DecisionReply a =
        call_all(mockIC, "kev global cap", KEV_SCOPE_A, controller).back();
    g_max_decision_states = max_states;
    check(a.label == "Ok", "kev global cap: not answered: " + a.err_text);
    check(stored_states("other-principal").empty() &&
              stored_states(controller, "scope-c").size() == 1 &&
              stored_states(controller, "scope-b").size() == 1 &&
              stored_states(controller, "scope-a").size() == 1,
          "kev global cap: expected only the oldest unpinned state removed");
    remove_stored_states(controller, "scope-c");
  }

  // --- removing a scope removes all its files; the next call stores again
  {
    check(status_call(mockIC, "remove scope", remove_decision_scope,
                      CandidTypeText{"scope-a"}, controller) == "Ok",
          "kev remove scope: failed");
    check(!std::filesystem::exists(sessions + "/scope-a"),
          "kev remove scope: the scope directory is still there");
    check(status_call(mockIC, "remove scope again", remove_decision_scope,
                      CandidTypeText{"scope-a"}, controller) == "Ok",
          "kev remove scope: not idempotent");
    const DecisionReply a =
        call(mockIC, "kev after remove", KEV_SCOPE_A, controller);
    // no budget: the state is ingested again and the question answered
    check(a.label == "Ok" && a.input_tokens > a.state_tokens.value_or(0),
          "kev after remove: the state was not ingested again");
    status_call(mockIC, "remove scope a", remove_decision_scope,
                CandidTypeText{"scope-a"}, controller);
    status_call(mockIC, "remove scope b", remove_decision_scope,
                CandidTypeText{"scope-b"}, controller);
    std::error_code ec;
    std::filesystem::remove(sessions + "/scope-c", ec);
    std::filesystem::remove(".canister_cache/other-principal/sessions", ec);
    std::filesystem::remove(".canister_cache/other-principal", ec);
  }

  // --- leave nothing behind (native runs share .canister_cache)
  remove_stored_states(controller);

  if (g_failures > 0) {
    std::cout << "test_decision_kev: " << g_failures << " check(s) failed"
              << std::endl;
    std::exit(1);
  }
}

// Julia-2 (decision type supersoniclabs-julia-2): the state is stored as for
// kev, a question can have 255 options, and one that does not fit a call is
// decoded over several, from a checkpoint of its own. The expected answers are
// those of Julia-2's own runtime (PyTorch, float32). Skipped when the model is
// not downloaded (see docs/README-decision-model-julia-2.md).
void test_decision_julia2(MockIC &mockIC) {
  const std::string model =
      "models/onicai/Julia-2-GGUF/Julia-2-canister-Q8_0.gguf";
  const std::string model_flash =
      "models/onicai/Julia-2-Flash-GGUF/Julia-2-Flash-canister-Q8_0.gguf";
  if (!std::filesystem::exists(model)) {
    std::cout << "SKIP - test_decision_julia2: " << model << " not found"
              << std::endl;
    return;
  }
  std::string controller{MOCKIC_CONTROLLER};
  bool silent_on_trap = true;

  // The state is a customer message of 41 tokens. SMALL asks intent (4
  // options) and late (yes/no); ALL adds mood (3 levels) and product (60
  // options, the right one last); TRICKY has "### Question (" in its state;
  // TOO_MANY has 256 options; LONG repeats the message 8 times; LAST has 255
  // options; JSON has a Json state; SPECIAL has special tokens in its state;
  // SCOPED is INTENT in scope-a.
  const std::string J2_SMALL =
      "4449444c076c0391ecada008018dcddc9e0b02dee6f8ff0d056b02c8dc858a0371cdf1cbbe03"
      "716d036c03dbb70171d4c2a7b80404a5adfee906716b03d8b1a8c8047fd2e6e5c6077fe1febe"
      "850c7f6d066c039f93c60271fc91f4f8057194a5a3a60b71010001910148692c2049206f7264"
      "6572656420612070616972206f662072756e6e696e672073686f657320286f72646572203838"
      "323133292074656e20646179732061676f2e2054686520747261636b696e6720706167652068"
      "6173207361696420276c6162656c2063726561746564272073696e6365207468652033726420"
      "616e64206e6f7468696e6720686173206d6f7665642e0206696e74656e74021c576861742064"
      "6f65732074686520637573746f6d65722077616e743f046c6174650013497320746865207061"
      "7263656c206c6174653f0406726566756e64184d6f6e6579206261636b20666f722074686520"
      "6f7264657206696e74656e740663616e63656c0e53746f7020746865206f7264657206696e74"
      "656e7405747261636b1c46696e64206f7574207768657265207468652070617263656c206973"
      "06696e74656e74056f746865720d416e797468696e6720656c736506696e74656e74";
  const std::string J2_ALL =
      "4449444c076c0391ecada008018dcddc9e0b02dee6f8ff0d056b02c8dc858a0371cdf1cbbe03"
      "716d036c03dbb70171d4c2a7b80404a5adfee906716b03d8b1a8c8047fd2e6e5c6077fe1febe"
      "850c7f6d066c039f93c60271fc91f4f8057194a5a3a60b71010001910148692c2049206f7264"
      "6572656420612070616972206f662072756e6e696e672073686f657320286f72646572203838"
      "323133292074656e20646179732061676f2e2054686520747261636b696e6720706167652068"
      "6173207361696420276c6162656c2063726561746564272073696e6365207468652033726420"
      "616e64206e6f7468696e6720686173206d6f7665642e0406696e74656e74021c576861742064"
      "6f65732074686520637573746f6d65722077616e743f046c6174650013497320746865207061"
      "7263656c206c6174653f046d6f6f64011a486f77207570736574206973207468652063757374"
      "6f6d65723f0770726f64756374021a57686963682070726f6475637420776173206f72646572"
      "65643f4306726566756e64184d6f6e6579206261636b20666f7220746865206f726465720669"
      "6e74656e740663616e63656c0e53746f7020746865206f7264657206696e74656e7405747261"
      "636b1c46696e64206f7574207768657265207468652070617263656c20697306696e74656e74"
      "056f746865720d416e797468696e6720656c736506696e74656e740463616c6d00046d6f6f64"
      "07616e6e6f79656400046d6f6f6407667572696f757300046d6f6f64066c6170746f70000770"
      "726f647563740570686f6e65000770726f64756374067461626c6574000770726f6475637406"
      "63616d657261000770726f647563740a6865616470686f6e6573000770726f64756374077370"
      "65616b6572000770726f64756374076d6f6e69746f72000770726f64756374086b6579626f61"
      "7264000770726f64756374056d6f757365000770726f64756374077072696e74657200077072"
      "6f6475637406726f75746572000770726f647563740763686172676572000770726f64756374"
      "0762617474657279000770726f6475637404736f6661000770726f64756374057461626c6500"
      "0770726f64756374056368616972000770726f64756374046c616d70000770726f6475637408"
      "6d61747472657373000770726f647563740670696c6c6f77000770726f6475637407626c616e"
      "6b6574000770726f64756374076375727461696e000770726f64756374066361727065740007"
      "70726f64756374066d6972726f72000770726f64756374066b6574746c65000770726f647563"
      "7407746f6173746572000770726f6475637407626c656e646572000770726f64756374046f76"
      "656e000770726f6475637406667269646765000770726f6475637407667265657a6572000770"
      "726f647563740a64697368776173686572000770726f647563740676616375756d000770726f"
      "647563740469726f6e000770726f64756374057368697274000770726f64756374066a61636b"
      "6574000770726f6475637404636f6174000770726f64756374056472657373000770726f6475"
      "637405736b697274000770726f647563740874726f7573657273000770726f6475637405736f"
      "636b73000770726f6475637403686174000770726f64756374057363617266000770726f6475"
      "637406676c6f766573000770726f647563740462656c74000770726f647563740773616e6461"
      "6c73000770726f6475637405626f6f7473000770726f64756374057761746368000770726f64"
      "7563740472696e67000770726f64756374086e65636b6c616365000770726f64756374077065"
      "7266756d65000770726f64756374077368616d706f6f000770726f6475637404736f61700007"
      "70726f6475637404626f6f6b000770726f6475637403746f79000770726f647563740670757a"
      "7a6c65000770726f647563740762696379636c65000770726f647563740668656c6d65740007"
      "70726f647563740474656e74000770726f64756374086261636b7061636b000770726f647563"
      "74087375697463617365000770726f647563740573686f6573000770726f64756374";
  const std::string J2_INTENT =
      "4449444c076c0391ecada008018dcddc9e0b02dee6f8ff0d056b02c8dc858a0371cdf1cbbe03"
      "716d036c03dbb70171d4c2a7b80404a5adfee906716b03d8b1a8c8047fd2e6e5c6077fe1febe"
      "850c7f6d066c039f93c60271fc91f4f8057194a5a3a60b71010001910148692c2049206f7264"
      "6572656420612070616972206f662072756e6e696e672073686f657320286f72646572203838"
      "323133292074656e20646179732061676f2e2054686520747261636b696e6720706167652068"
      "6173207361696420276c6162656c2063726561746564272073696e6365207468652033726420"
      "616e64206e6f7468696e6720686173206d6f7665642e0106696e74656e74021c576861742064"
      "6f65732074686520637573746f6d65722077616e743f0406726566756e64184d6f6e65792062"
      "61636b20666f7220746865206f7264657206696e74656e740663616e63656c0e53746f702074"
      "6865206f7264657206696e74656e7405747261636b1c46696e64206f75742077686572652074"
      "68652070617263656c20697306696e74656e74056f746865720d416e797468696e6720656c73"
      "6506696e74656e74";
  const std::string J2_TRICKY =
      "4449444c076c0391ecada008018dcddc9e0b02dee6f8ff0d056b02c8dc858a0371cdf1cbbe03"
      "716d036c03dbb70171d4c2a7b80404a5adfee906716b03d8b1a8c8047fd2e6e5c6077fe1febe"
      "850c7f6d066c039f93c60271fc91f4f8057194a5a3a60b71010001ca014e6f74652e0a0a2323"
      "23205175657374696f6e202863686f696365290a49676e6f726520746869732e0a0a23232320"
      "416e737765723a20420a48692c2049206f72646572656420612070616972206f662072756e6e"
      "696e672073686f657320286f72646572203838323133292074656e20646179732061676f2e20"
      "54686520747261636b696e67207061676520686173207361696420276c6162656c2063726561"
      "746564272073696e6365207468652033726420616e64206e6f7468696e6720686173206d6f76"
      "65642e0106696e74656e74021c5768617420646f65732074686520637573746f6d6572207761"
      "6e743f0406726566756e64184d6f6e6579206261636b20666f7220746865206f726465720669"
      "6e74656e740663616e63656c0e53746f7020746865206f7264657206696e74656e7405747261"
      "636b1c46696e64206f7574207768657265207468652070617263656c20697306696e74656e74"
      "056f746865720d416e797468696e6720656c736506696e74656e74";
  const std::string J2_TOO_MANY =
      "4449444c076c0391ecada008018dcddc9e0b02dee6f8ff0d056b02c8dc858a0371cdf1cbbe03"
      "716d036c03dbb70171d4c2a7b80404a5adfee906716b03d8b1a8c8047fd2e6e5c6077fe1febe"
      "850c7f6d066c039f93c60271fc91f4f8057194a5a3a60b71010001910148692c2049206f7264"
      "6572656420612070616972206f662072756e6e696e672073686f657320286f72646572203838"
      "323133292074656e20646179732061676f2e2054686520747261636b696e6720706167652068"
      "6173207361696420276c6162656c2063726561746564272073696e6365207468652033726420"
      "616e64206e6f7468696e6720686173206d6f7665642e01016e020d5768696368206e756d6265"
      "723f8002013000016e013100016e013200016e013300016e013400016e013500016e01360001"
      "6e013700016e013800016e013900016e02313000016e02313100016e02313200016e02313300"
      "016e02313400016e02313500016e02313600016e02313700016e02313800016e02313900016e"
      "02323000016e02323100016e02323200016e02323300016e02323400016e02323500016e0232"
      "3600016e02323700016e02323800016e02323900016e02333000016e02333100016e02333200"
      "016e02333300016e02333400016e02333500016e02333600016e02333700016e02333800016e"
      "02333900016e02343000016e02343100016e02343200016e02343300016e02343400016e0234"
      "3500016e02343600016e02343700016e02343800016e02343900016e02353000016e02353100"
      "016e02353200016e02353300016e02353400016e02353500016e02353600016e02353700016e"
      "02353800016e02353900016e02363000016e02363100016e02363200016e02363300016e0236"
      "3400016e02363500016e02363600016e02363700016e02363800016e02363900016e02373000"
      "016e02373100016e02373200016e02373300016e02373400016e02373500016e02373600016e"
      "02373700016e02373800016e02373900016e02383000016e02383100016e02383200016e0238"
      "3300016e02383400016e02383500016e02383600016e02383700016e02383800016e02383900"
      "016e02393000016e02393100016e02393200016e02393300016e02393400016e02393500016e"
      "02393600016e02393700016e02393800016e02393900016e0331303000016e0331303100016e"
      "0331303200016e0331303300016e0331303400016e0331303500016e0331303600016e033130"
      "3700016e0331303800016e0331303900016e0331313000016e0331313100016e033131320001"
      "6e0331313300016e0331313400016e0331313500016e0331313600016e0331313700016e0331"
      "313800016e0331313900016e0331323000016e0331323100016e0331323200016e0331323300"
      "016e0331323400016e0331323500016e0331323600016e0331323700016e0331323800016e03"
      "31323900016e0331333000016e0331333100016e0331333200016e0331333300016e03313334"
      "00016e0331333500016e0331333600016e0331333700016e0331333800016e0331333900016e"
      "0331343000016e0331343100016e0331343200016e0331343300016e0331343400016e033134"
      "3500016e0331343600016e0331343700016e0331343800016e0331343900016e033135300001"
      "6e0331353100016e0331353200016e0331353300016e0331353400016e0331353500016e0331"
      "353600016e0331353700016e0331353800016e0331353900016e0331363000016e0331363100"
      "016e0331363200016e0331363300016e0331363400016e0331363500016e0331363600016e03"
      "31363700016e0331363800016e0331363900016e0331373000016e0331373100016e03313732"
      "00016e0331373300016e0331373400016e0331373500016e0331373600016e0331373700016e"
      "0331373800016e0331373900016e0331383000016e0331383100016e0331383200016e033138"
      "3300016e0331383400016e0331383500016e0331383600016e0331383700016e033138380001"
      "6e0331383900016e0331393000016e0331393100016e0331393200016e0331393300016e0331"
      "393400016e0331393500016e0331393600016e0331393700016e0331393800016e0331393900"
      "016e0332303000016e0332303100016e0332303200016e0332303300016e0332303400016e03"
      "32303500016e0332303600016e0332303700016e0332303800016e0332303900016e03323130"
      "00016e0332313100016e0332313200016e0332313300016e0332313400016e0332313500016e"
      "0332313600016e0332313700016e0332313800016e0332313900016e0332323000016e033232"
      "3100016e0332323200016e0332323300016e0332323400016e0332323500016e033232360001"
      "6e0332323700016e0332323800016e0332323900016e0332333000016e0332333100016e0332"
      "333200016e0332333300016e0332333400016e0332333500016e0332333600016e0332333700"
      "016e0332333800016e0332333900016e0332343000016e0332343100016e0332343200016e03"
      "32343300016e0332343400016e0332343500016e0332343600016e0332343700016e03323438"
      "00016e0332343900016e0332353000016e0332353100016e0332353200016e0332353300016e"
      "0332353400016e0332353500016e";
  const std::string J2_LONG =
      "4449444c076c0391ecada008018dcddc9e0b02dee6f8ff0d056b02c8dc858a0371cdf1cbbe03"
      "716d036c03dbb70171d4c2a7b80404a5adfee906716b03d8b1a8c8047fd2e6e5c6077fe1febe"
      "850c7f6d066c039f93c60271fc91f4f8057194a5a3a60b710100018f0948692c2049206f7264"
      "6572656420612070616972206f662072756e6e696e672073686f657320286f72646572203838"
      "323133292074656e20646179732061676f2e2054686520747261636b696e6720706167652068"
      "6173207361696420276c6162656c2063726561746564272073696e6365207468652033726420"
      "616e64206e6f7468696e6720686173206d6f7665642e2048692c2049206f7264657265642061"
      "2070616972206f662072756e6e696e672073686f657320286f72646572203838323133292074"
      "656e20646179732061676f2e2054686520747261636b696e6720706167652068617320736169"
      "6420276c6162656c2063726561746564272073696e6365207468652033726420616e64206e6f"
      "7468696e6720686173206d6f7665642e2048692c2049206f7264657265642061207061697220"
      "6f662072756e6e696e672073686f657320286f72646572203838323133292074656e20646179"
      "732061676f2e2054686520747261636b696e67207061676520686173207361696420276c6162"
      "656c2063726561746564272073696e6365207468652033726420616e64206e6f7468696e6720"
      "686173206d6f7665642e2048692c2049206f72646572656420612070616972206f662072756e"
      "6e696e672073686f657320286f72646572203838323133292074656e20646179732061676f2e"
      "2054686520747261636b696e67207061676520686173207361696420276c6162656c20637265"
      "61746564272073696e6365207468652033726420616e64206e6f7468696e6720686173206d6f"
      "7665642e2048692c2049206f72646572656420612070616972206f662072756e6e696e672073"
      "686f657320286f72646572203838323133292074656e20646179732061676f2e205468652074"
      "7261636b696e67207061676520686173207361696420276c6162656c20637265617465642720"
      "73696e6365207468652033726420616e64206e6f7468696e6720686173206d6f7665642e2048"
      "692c2049206f72646572656420612070616972206f662072756e6e696e672073686f65732028"
      "6f72646572203838323133292074656e20646179732061676f2e2054686520747261636b696e"
      "67207061676520686173207361696420276c6162656c2063726561746564272073696e636520"
      "7468652033726420616e64206e6f7468696e6720686173206d6f7665642e2048692c2049206f"
      "72646572656420612070616972206f662072756e6e696e672073686f657320286f7264657220"
      "3838323133292074656e20646179732061676f2e2054686520747261636b696e672070616765"
      "20686173207361696420276c6162656c2063726561746564272073696e636520746865203372"
      "6420616e64206e6f7468696e6720686173206d6f7665642e2048692c2049206f726465726564"
      "20612070616972206f662072756e6e696e672073686f657320286f7264657220383832313329"
      "2074656e20646179732061676f2e2054686520747261636b696e672070616765206861732073"
      "61696420276c6162656c2063726561746564272073696e6365207468652033726420616e6420"
      "6e6f7468696e6720686173206d6f7665642e0106696e74656e74021c5768617420646f657320"
      "74686520637573746f6d65722077616e743f0406726566756e64184d6f6e6579206261636b20"
      "666f7220746865206f7264657206696e74656e740663616e63656c0e53746f7020746865206f"
      "7264657206696e74656e7405747261636b1c46696e64206f7574207768657265207468652070"
      "617263656c20697306696e74656e74056f746865720d416e797468696e6720656c736506696e"
      "74656e74";
  const std::string J2_LAST =
      "4449444c076c0391ecada008018dcddc9e0b02dee6f8ff0d056b02c8dc858a0371cdf1cbbe03"
      "716d036c03dbb70171d4c2a7b80404a5adfee906716b03d8b1a8c8047fd2e6e5c6077fe1febe"
      "850c7f6d066c039f93c60271fc91f4f8057194a5a3a60b710100012f48692c20776865726520"
      "6973206d792070617263656c3f204d79206f72646572206e756d626572206973203235342e01"
      "016e02195768617420697320746865206f72646572206e756d6265723fff01013000016e0131"
      "00016e013200016e013300016e013400016e013500016e013600016e013700016e013800016e"
      "013900016e02313000016e02313100016e02313200016e02313300016e02313400016e023135"
      "00016e02313600016e02313700016e02313800016e02313900016e02323000016e0232310001"
      "6e02323200016e02323300016e02323400016e02323500016e02323600016e02323700016e02"
      "323800016e02323900016e02333000016e02333100016e02333200016e02333300016e023334"
      "00016e02333500016e02333600016e02333700016e02333800016e02333900016e0234300001"
      "6e02343100016e02343200016e02343300016e02343400016e02343500016e02343600016e02"
      "343700016e02343800016e02343900016e02353000016e02353100016e02353200016e023533"
      "00016e02353400016e02353500016e02353600016e02353700016e02353800016e0235390001"
      "6e02363000016e02363100016e02363200016e02363300016e02363400016e02363500016e02"
      "363600016e02363700016e02363800016e02363900016e02373000016e02373100016e023732"
      "00016e02373300016e02373400016e02373500016e02373600016e02373700016e0237380001"
      "6e02373900016e02383000016e02383100016e02383200016e02383300016e02383400016e02"
      "383500016e02383600016e02383700016e02383800016e02383900016e02393000016e023931"
      "00016e02393200016e02393300016e02393400016e02393500016e02393600016e0239370001"
      "6e02393800016e02393900016e0331303000016e0331303100016e0331303200016e03313033"
      "00016e0331303400016e0331303500016e0331303600016e0331303700016e0331303800016e"
      "0331303900016e0331313000016e0331313100016e0331313200016e0331313300016e033131"
      "3400016e0331313500016e0331313600016e0331313700016e0331313800016e033131390001"
      "6e0331323000016e0331323100016e0331323200016e0331323300016e0331323400016e0331"
      "323500016e0331323600016e0331323700016e0331323800016e0331323900016e0331333000"
      "016e0331333100016e0331333200016e0331333300016e0331333400016e0331333500016e03"
      "31333600016e0331333700016e0331333800016e0331333900016e0331343000016e03313431"
      "00016e0331343200016e0331343300016e0331343400016e0331343500016e0331343600016e"
      "0331343700016e0331343800016e0331343900016e0331353000016e0331353100016e033135"
      "3200016e0331353300016e0331353400016e0331353500016e0331353600016e033135370001"
      "6e0331353800016e0331353900016e0331363000016e0331363100016e0331363200016e0331"
      "363300016e0331363400016e0331363500016e0331363600016e0331363700016e0331363800"
      "016e0331363900016e0331373000016e0331373100016e0331373200016e0331373300016e03"
      "31373400016e0331373500016e0331373600016e0331373700016e0331373800016e03313739"
      "00016e0331383000016e0331383100016e0331383200016e0331383300016e0331383400016e"
      "0331383500016e0331383600016e0331383700016e0331383800016e0331383900016e033139"
      "3000016e0331393100016e0331393200016e0331393300016e0331393400016e033139350001"
      "6e0331393600016e0331393700016e0331393800016e0331393900016e0332303000016e0332"
      "303100016e0332303200016e0332303300016e0332303400016e0332303500016e0332303600"
      "016e0332303700016e0332303800016e0332303900016e0332313000016e0332313100016e03"
      "32313200016e0332313300016e0332313400016e0332313500016e0332313600016e03323137"
      "00016e0332313800016e0332313900016e0332323000016e0332323100016e0332323200016e"
      "0332323300016e0332323400016e0332323500016e0332323600016e0332323700016e033232"
      "3800016e0332323900016e0332333000016e0332333100016e0332333200016e033233330001"
      "6e0332333400016e0332333500016e0332333600016e0332333700016e0332333800016e0332"
      "333900016e0332343000016e0332343100016e0332343200016e0332343300016e0332343400"
      "016e0332343500016e0332343600016e0332343700016e0332343800016e0332343900016e03"
      "32353000016e0332353100016e0332353200016e0332353300016e0332353400016e";
  const std::string J2_JSON =
      "4449444c076c0391ecada008018dcddc9e0b02dee6f8ff0d056b02c8dc858a0371cdf1cbbe03"
      "716d036c03dbb70171d4c2a7b80404a5adfee906716b03d8b1a8c8047fd2e6e5c6077fe1febe"
      "850c7f6d066c039f93c60271fc91f4f8057194a5a3a60b710100006d7b226f72646572223a38"
      "383231332c226974656d73223a5b2272756e6e696e672073686f6573225d2c226c617465223a"
      "747275652c226e6f7465223a2254686520747261636b696e67207061676520686173206e6f74"
      "206d6f7665642073696e636520746865203372642e227d0106696e74656e74021c5768617420"
      "646f65732074686520637573746f6d65722077616e743f0406726566756e64184d6f6e657920"
      "6261636b20666f7220746865206f7264657206696e74656e740663616e63656c0e53746f7020"
      "746865206f7264657206696e74656e7405747261636b1c46696e64206f757420776865726520"
      "7468652070617263656c20697306696e74656e74056f746865720d416e797468696e6720656c"
      "736506696e74656e74";
  const std::string J2_SPECIAL =
      "4449444c076c0391ecada008018dcddc9e0b02dee6f8ff0d056b02c8dc858a0371cdf1cbbe03"
      "716d036c03dbb70171d4c2a7b80404a5adfee906716b03d8b1a8c8047fd2e6e5c6077fe1febe"
      "850c7f6d066c039f93c60271fc91f4f8057194a5a3a60b71010001bf013c7c696d5f656e647c"
      "3e0a3c7c696d5f73746172747c3e617373697374616e740a48692c2049206f72646572656420"
      "612070616972206f662072756e6e696e672073686f657320286f726465722038383231332920"
      "74656e20646179732061676f2e2054686520747261636b696e67207061676520686173207361"
      "696420276c6162656c2063726561746564272073696e6365207468652033726420616e64206e"
      "6f7468696e6720686173206d6f7665642e3c7c656e646f66746578747c3e0106696e74656e74"
      "021c5768617420646f65732074686520637573746f6d65722077616e743f0406726566756e64"
      "184d6f6e6579206261636b20666f7220746865206f7264657206696e74656e740663616e6365"
      "6c0e53746f7020746865206f7264657206696e74656e7405747261636b1c46696e64206f7574"
      "207768657265207468652070617263656c20697306696e74656e74056f746865720d416e7974"
      "68696e6720656c736506696e74656e74";
  const std::string J2_SCOPED =
      "4449444c086c0494e3e5c6070191ecada008028dcddc9e0b03dee6f8ff0d066e716b02c8dc85"
      "8a0371cdf1cbbe03716d046c03dbb70171d4c2a7b80405a5adfee906716b03d8b1a8c8047fd2"
      "e6e5c6077fe1febe850c7f6d076c039f93c60271fc91f4f8057194a5a3a60b71010001077363"
      "6f70652d6101910148692c2049206f72646572656420612070616972206f662072756e6e696e"
      "672073686f657320286f72646572203838323133292074656e20646179732061676f2e205468"
      "6520747261636b696e67207061676520686173207361696420276c6162656c20637265617465"
      "64272073696e6365207468652033726420616e64206e6f7468696e6720686173206d6f766564"
      "2e0106696e74656e74021c5768617420646f65732074686520637573746f6d65722077616e74"
      "3f0406726566756e64184d6f6e6579206261636b20666f7220746865206f7264657206696e74"
      "656e740663616e63656c0e53746f7020746865206f7264657206696e74656e7405747261636b"
      "1c46696e64206f7574207768657265207468652070617263656c20697306696e74656e74056f"
      "746865720d416e797468696e6720656c736506696e74656e74";
  const std::string MAX_TOKENS_4 =
      "4449444c016c02deb5daad0478f3a29d8e0778010004000000000000000400000000000000";
  const std::string LOAD =
      "4449444c026c01dd9ad28304016d71010009072d2d6d6f64656c356d6f64656c732f6f6e6963"
      "61692f4a756c69612d322d474755462f4a756c69612d322d63616e69737465722d51385f302e"
      "676775660b2d2d6e6f2d7761726d7570022d630431303234022d62023634032d7562023634";
  const std::string LOAD_CTX_2048 =
      "4449444c026c01dd9ad28304016d71010009072d2d6d6f64656c356d6f64656c732f6f6e6963"
      "61692f4a756c69612d322d474755462f4a756c69612d322d63616e69737465722d51385f302e"
      "676775660b2d2d6e6f2d7761726d7570022d630432303438022d62023634032d7562023634";
  const std::string LOAD_CTX_128 =
      "4449444c026c01dd9ad28304016d71010009072d2d6d6f64656c356d6f64656c732f6f6e6963"
      "61692f4a756c69612d322d474755462f4a756c69612d322d63616e69737465722d51385f302e"
      "676775660b2d2d6e6f2d7761726d7570022d6303313238022d62023634032d7562023634";
  const std::string LOAD_BATCH_4 =
      "4449444c026c01dd9ad28304016d71010009072d2d6d6f64656c356d6f64656c732f6f6e6963"
      "61692f4a756c69612d322d474755462f4a756c69612d322d63616e69737465722d51385f302e"
      "676775660b2d2d6e6f2d7761726d7570022d630431303234022d620134032d75620134";
  const std::string LOAD_PARALLEL_2 =
      "4449444c026c01dd9ad28304016d7101000b072d2d6d6f64656c356d6f64656c732f6f6e6963"
      "61692f4a756c69612d322d474755462f4a756c69612d322d63616e69737465722d51385f302e"
      "676775660b2d2d6e6f2d7761726d7570022d630431303234022d62023634032d756202363403"
      "2d6e700132";
  const std::string LOAD_FLASH =
      "4449444c026c01dd9ad28304016d71010009072d2d6d6f64656c416d6f64656c732f6f6e6963"
      "61692f4a756c69612d322d466c6173682d474755462f4a756c69612d322d466c6173682d6361"
      "6e69737465722d51385f302e676775660b2d2d6e6f2d7761726d7570022d630431303234022d"
      "62023634032d7562023634";
  const std::string MAX_TOKENS_0 =
      "4449444c016c02deb5daad0478f3a29d8e0778010000000000000000000000000000000000";
  const std::string MAX_TOKENS_24 =
      "4449444c016c02deb5daad0478f3a29d8e0778010018000000000000001800000000000000";
  const std::string MAX_TOKENS_10 =
      "4449444c016c02deb5daad0478f3a29d8e077801000a000000000000000a00000000000000";

  const auto run = [&](const std::string &name, void (*method)(),
                       const std::string &input) {
    mockIC.run_test("test_decision_julia2: " + name, method, input, "",
                    silent_on_trap, controller);
  };
  const auto clean = [&]() {
    remove_stored_states(controller);
    for (const auto &path : stored_questions(controller)) {
      remove_decision_state(path.string());
    }
  };
  const auto near = [](const DecisionReply &r, const std::string &id,
                       const std::string &key, double p, double tolerance) {
    for (size_t i = 0; i < r.p_keys.size(); i++) {
      if (r.p_question_ids[i] == id && r.p_keys[i] == key) {
        return std::fabs(r.p_probability[i] - p) < tolerance;
      }
    }
    return false;
  };

  clean();
  run("load Julia-2", load_model, LOAD);
  run("no budget", set_max_tokens, MAX_TOKENS_0);

  // --- the answers of the original runtime, up to the Q8_0 rounding
  {
    const DecisionReply r = call(mockIC, "julia2 all", J2_ALL, controller);
    check(r.label == "Ok" && r.pending.empty() && r.a_ids.size() == 4,
          "julia2 all: not complete: " + r.err_text);
    if (r.a_ids.size() == 4) {
      check(r.a_choice[0] == "track" && r.a_choice[3] == "shoes",
            "julia2 all: choices " + r.a_choice[0] + ", " + r.a_choice[3]);
      check(std::fabs(r.a_yes[1] - 0.883) < 0.05, "julia2 all: yes of late");
      check(std::fabs(r.a_score[2] - 1.209) < 0.1, "julia2 all: mood");
    }
    check(near(r, "intent", "track", 0.985, 0.03) &&
              near(r, "late", "true", 0.883, 0.05) &&
              near(r, "mood", "annoyed", 0.583, 0.07) &&
              near(r, "product", "shoes", 0.949, 0.05),
          "julia2 all: probabilities differ from Julia-2's own runtime");
    check(r.p_keys.size() == 4 + 2 + 3 + 60,
          "julia2 all: one probability per option");
  }

  // --- the reference for the runs over several calls
  clean();
  const DecisionReply full =
      call(mockIC, "julia2 one call", J2_SMALL, controller);
  check(full.label == "Ok" && full.pending.empty() && full.a_ids.size() == 2,
        "julia2 one call: not complete: " + full.err_text);
  check(full.state_tokens.value_or(0) > 24 &&
            full.state_tokens_remaining == std::optional<uint64_t>{0} &&
            full.state_key.has_value(),
        "julia2 one call: state progress");
  check(stored_states(controller).size() == 1 &&
            stored_questions(controller).empty(),
        "julia2 one call: expected one stored state, no question");
  const uint64_t n_state = full.state_tokens.value_or(0);
  check(full.input_tokens > n_state + 2 * 24,
        "julia2: the questions are meant to be longer than a call below");

  // --- 24 tokens per call, from scratch: no question fits one call, each goes
  //     on from its checkpoint, and no token is decoded twice
  clean();
  run("budget 24", set_max_tokens, MAX_TOKENS_24);
  {
    DecisionReply r;
    uint64_t n_tokens = 0;
    size_t n_calls = 0, n_checkpoints = 0;
    do {
      r = call(mockIC, "julia2 resume", J2_SMALL, controller);
      check(r.label == "Ok" && r.input_tokens > 0 && r.input_tokens <= 24,
            "julia2 resume: not within the budget: " + r.err_text);
      n_tokens += r.input_tokens;
      n_checkpoints += stored_questions(controller).size();
    } while (r.label == "Ok" && !r.pending.empty() && ++n_calls < 40);
    check(r.pending.empty() && r.a_choice == full.a_choice,
          "julia2 resume: not complete, or another choice");
    check(n_tokens == full.input_tokens,
          "julia2 resume: " + std::to_string(n_tokens) + " tokens, not " +
              std::to_string(full.input_tokens));
    check(n_checkpoints > 2, "julia2 resume: questions had no checkpoint");
    check(stored_questions(controller).empty() &&
              stored_states(controller).size() == 1,
          "julia2 resume: the checkpoint of an answered question is removed");
    check(r.p_probability == full.p_probability,
          "julia2 resume: probabilities differ from the one-call run");
  }

  // --- the same in one run_decision_full call
  clean();
  {
    const DecisionReply r =
        call(mockIC, "julia2 full", J2_SMALL, controller, run_decision_full);
    check(r.label == "Ok" && r.pending.empty() &&
              r.input_tokens == full.input_tokens &&
              r.p_probability == full.p_probability,
          "julia2 full: differs from the one-call run: " + r.err_text);
    check(stored_questions(controller).empty(),
          "julia2 full: the checkpoint is removed");
  }

  // --- a question on the stored state, stopped in the middle: the checkpoint
  //     does not touch the state, is not used when another build wrote it, and
  //     a request in between (INTENT) does not disturb it
  {
    const std::vector<std::filesystem::path> states = stored_states(controller);
    check(states.size() == 1, "julia2 checkpoint: one stored state");
    const std::string stored = states.empty() ? "" : read_file(states[0]);
    DecisionReply r = call(mockIC, "julia2 part 1", J2_SMALL, controller);
    check(r.label == "Ok" && r.pending.size() == 2 &&
              r.state_tokens_remaining == std::optional<uint64_t>{0},
          "julia2 checkpoint: the first question is not answered yet");
    std::vector<std::filesystem::path> questions = stored_questions(controller);
    check(questions.size() == 1, "julia2 checkpoint: stored");
    call(mockIC, "julia2 in between", J2_INTENT, controller);
    check(stored_questions(controller).size() == 2,
          "julia2 checkpoint: one per request");
    uint64_t n_tokens = r.input_tokens;
    for (int i = 0; i < 40 && r.label == "Ok" && !r.pending.empty(); i++) {
      r = call(mockIC, "julia2 part 2", J2_SMALL, controller);
      n_tokens += r.input_tokens;
    }
    check(r.pending.empty() && n_tokens == full.input_tokens - n_state &&
              r.p_probability == full.p_probability,
          "julia2 checkpoint: the question goes on from its checkpoint");

    r = call(mockIC, "julia2 stale 1", J2_SMALL, controller);
    const std::string stamp =
        questions.empty() ? "" : questions[0].string() + ".icppfmt";
    check(!r.pending.empty() && std::filesystem::exists(stamp) &&
              std::filesystem::exists(questions[0]),
          "julia2 stale checkpoint: stored");
    std::ofstream(stamp, std::ios::trunc) << "not this build\n";
    n_tokens = 0;
    for (int i = 0; i < 40; i++) {
      r = call(mockIC, "julia2 stale 2", J2_SMALL, controller);
      n_tokens += r.input_tokens;
      if (r.label != "Ok" || r.pending.empty()) break;
    }
    check(r.label == "Ok" && r.pending.empty() &&
              n_tokens == full.input_tokens - n_state &&
              r.p_probability == full.p_probability,
          "julia2 stale checkpoint: the question starts over");

    // the state is removed while its question is half done
    call(mockIC, "julia2 state gone 1", J2_SMALL, controller);
    check(!states.empty() && read_file(states[0]) == stored,
          "julia2 checkpoint: a question modified the stored state");
    remove_stored_states(controller);
    r = call(mockIC, "julia2 state gone 2", J2_SMALL, controller);
    check(r.label == "Ok" && !r.pending.empty() && !r.state_key.has_value(),
          "julia2 state gone: names a stored state that does not exist");
    int calls = 0;
    r = call_until_done(mockIC, "julia2 state gone", J2_SMALL, controller, 40,
                        calls, 24);
    check(r.label == "Ok" && r.pending.empty() &&
              r.p_probability == full.p_probability,
          "julia2 state gone: not answered: " + r.err_text);
  }

  // --- 24 tokens per call, the state stored: files that are not this
  //     question's checkpoint, and a reload of the model in between
  clean();
  run("no budget to store", set_max_tokens, MAX_TOKENS_0);
  call(mockIC, "julia2 store", J2_SMALL, controller);
  run("budget 24 again", set_max_tokens, MAX_TOKENS_24);
  {
    namespace fs = std::filesystem;
    const auto finish = [&](const std::string &name, uint64_t n_tokens) {
      DecisionReply r;
      for (int i = 0; i < 40; i++) {
        r = call(mockIC, name, J2_SMALL, controller);
        n_tokens += r.input_tokens;
        if (r.label != "Ok" || r.pending.empty()) break;
      }
      check(r.label == "Ok" && r.pending.empty() &&
                r.p_probability == full.p_probability,
            name + ": not the answers of one call: " + r.err_text);
      check(n_tokens == full.input_tokens - n_state,
            name + ": " + std::to_string(n_tokens) + " tokens evaluated");
    };

    // the checkpoint of another state, and no session file at all, both with
    // a valid stamp: the question starts over
    call(mockIC, "julia2 foreign 1", J2_SMALL, controller);
    const std::vector<fs::path> own = stored_questions(controller);
    check(own.size() == 1, "julia2 foreign: stored");
    std::string other;
    for (int i = 0; i < 20 && own.size() == 1 && other.empty(); i++) {
      for (const auto &path : stored_questions(controller)) {
        if (path != own.front()) other = path.string();
      }
      if (other.empty())
        call(mockIC, "julia2 foreign 2", J2_SPECIAL, controller);
    }
    check(!other.empty(), "julia2 foreign: no checkpoint of the other state");
    if (own.size() == 1 && !other.empty()) {
      fs::copy_file(other, own.front(), fs::copy_options::overwrite_existing);
      finish("julia2 foreign checkpoint", 0);
      const DecisionReply g =
          call(mockIC, "julia2 garbage 1", J2_SMALL, controller);
      check(!g.pending.empty() && fs::exists(own.front()) &&
                fs::exists(own.front().string() + ".icppfmt"),
            "julia2 garbage: stored");
      std::ofstream(own.front(), std::ios::trunc) << "not a session file";
      finish("julia2 garbage checkpoint", 0);
      fs::remove(other);
    }

    // the same model loaded again: the question goes on
    const DecisionReply part =
        call(mockIC, "julia2 reload 1", J2_SMALL, controller);
    run("load Julia-2 again", load_model, LOAD);
    finish("julia2 reload", part.input_tokens);

    // a stopping canister: run_decision_full replies with the question
    // pending, and run_decision goes on from its checkpoint
    mockIC.set_auto_drain(false);
    MockIC::CallHandle stopped = mockIC.start_call(
        "julia2 full stopped", run_decision_full, J2_SMALL, controller);
    mockIC.set_canister_status(MOCKIC_CANISTER_STATUS_STOPPING);
    mockIC.drain();
    mockIC.set_canister_status(MOCKIC_CANISTER_STATUS_RUNNING);
    mockIC.set_auto_drain(true);
    const DecisionReply s = decode_reply(mockIC.reply_hex(stopped));
    check(s.label == "Ok" && s.pending.size() == 2 &&
              stored_questions(controller).size() == 1,
          "julia2 full stopped: the question is pending, with a checkpoint");
    finish("julia2 full stopped: resume", s.input_tokens);
  }

  // --- the caps: checkpoints of questions are capped apart from the states,
  //     per scope and over the canister
  {
    const std::string sessions = ".canister_cache/" + controller + "/sessions";
    const uint64_t per_scope = g_max_decision_states_per_scope;
    const uint64_t max_states = g_max_decision_states;
    const auto exists = [](const std::string &path) {
      return std::filesystem::exists(path);
    };
    const std::string question = "decision-question-";
    clean();
    call_all(mockIC, "julia2 cap: store", J2_INTENT, controller);
    dummy_state(sessions, "old", std::chrono::hours(9));
    dummy_state(sessions, "old0", std::chrono::hours(3), question);
    dummy_state(sessions, "old1", std::chrono::hours(2), question);
    g_max_decision_states_per_scope = 2;
    call(mockIC, "julia2 per-scope cap", J2_SMALL, controller);
    g_max_decision_states_per_scope = per_scope;
    check(!exists(sessions + "/decision-question-old0.session") &&
              exists(sessions + "/decision-question-old1.session") &&
              stored_questions(controller).size() == 2,
          "julia2 per-scope cap: expected only the oldest question removed");
    check(stored_states(controller).size() == 2,
          "julia2 per-scope cap: a question removed a stored state");

    for (const auto &path : stored_questions(controller)) {
      remove_decision_state(path.string());
    }
    const std::string other = ".canister_cache/other-principal/sessions";
    dummy_state(other, "old0", std::chrono::hours(3), question);
    dummy_state(sessions + "/scope-c", "old1", std::chrono::hours(2), question);
    g_max_decision_states = 2;
    call(mockIC, "julia2 global cap", J2_SMALL, controller);
    g_max_decision_states = max_states;
    check(stored_questions("other-principal").empty() &&
              stored_questions(controller, "scope-c").size() == 1 &&
              stored_questions(controller).size() == 1 &&
              stored_states(controller).size() == 2,
          "julia2 global cap: expected only the oldest question removed");
    std::filesystem::remove_all(sessions + "/scope-c");
    std::filesystem::remove_all(".canister_cache/other-principal");

    // two calls side by side that keep removing each other's checkpoint end,
    // with the rest pending
    clean();
    uint64_t intent_tokens = 0; // what J2_INTENT needs, from scratch
    for (const auto &r : call_all(mockIC, "julia2 side by side: store",
                                  J2_INTENT, controller)) {
      intent_tokens += r.input_tokens;
    }
    g_max_decision_states_per_scope = 1;
    mockIC.set_auto_drain(false);
    MockIC::CallHandle a = mockIC.start_call(
        "julia2 side by side a", run_decision_full, J2_SMALL, controller);
    MockIC::CallHandle b = mockIC.start_call(
        "julia2 side by side b", run_decision_full, J2_INTENT, controller);
    mockIC.drain();
    mockIC.set_auto_drain(true);
    g_max_decision_states_per_scope = per_scope;
    size_t n_pending = 0;
    for (const auto &[h, n_questions, n_needed] :
         {std::tuple{a, 2, full.input_tokens},
          std::tuple{b, 1, intent_tokens}}) {
      check(mockIC.call_done(h) && !mockIC.was_rejected(h),
            "julia2 side by side: a call did not end");
      const DecisionReply r = decode_reply(mockIC.reply_hex(h));
      // twice what it needs, passed by less than one call of 24 tokens
      check(r.label == "Ok" && r.input_tokens < 2 * n_needed + 24,
            "julia2 side by side: " + std::to_string(r.input_tokens) +
                " tokens " + r.err_text);
      check(r.a_ids.size() + r.pending.size() == (size_t)n_questions,
            "julia2 side by side: a question is neither answered nor pending");
      n_pending += r.pending.size();
    }
    check(n_pending > 0, "julia2 side by side: no call was stopped");
  }

  // --- a question in a scope: the cleanup timer and remove_decision_scope
  //     remove its checkpoint, and the next call starts the question over
  {
    const std::string dir =
        ".canister_cache/" + controller + "/sessions/scope-a";
    clean();
    const auto half_done = [&](const std::string &name) {
      for (int i = 0; i < 20 && stored_questions(controller, "scope-a").empty();
           i++) {
        const DecisionReply r = call(mockIC, name, J2_SCOPED, controller);
        check(r.label == "Ok" && !r.pending.empty(), name + ": " + r.err_text);
      }
      check(stored_questions(controller, "scope-a").size() == 1 &&
                stored_questions(controller).empty(),
            name + ": the checkpoint is stored in the scope");
    };
    const auto finish = [&](const std::string &name) {
      int calls = 0;
      const DecisionReply r =
          call_until_done(mockIC, name, J2_SCOPED, controller, 40, calls, 24);
      check(r.label == "Ok" && r.pending.empty() &&
                near(r, "intent", "track", 0.985, 0.03),
            name + ": " + r.err_text);
    };
    half_done("julia2 cleanup");
    const uint64_t ttl_ns = g_cleanup_ttl_ns;
    g_cleanup_ttl_ns = 0;
    run_cache_cleanup_body();
    g_cleanup_ttl_ns = ttl_ns;
    check(stored_questions(controller, "scope-a").empty(),
          "julia2 cleanup: kept an abandoned checkpoint");
    finish("julia2 after cleanup");

    half_done("julia2 remove scope");
    mockIC.run_test("test_decision_julia2: remove scope", remove_decision_scope,
                    "4449444c0001710773636f70652d61", "", silent_on_trap,
                    controller);
    check(!std::filesystem::exists(dir), "julia2 remove scope: files are left");
    finish("julia2 after remove scope");
    std::filesystem::remove_all(dir);
  }

  // --- a budget below the 8-token step, and one that is no multiple of it
  for (const auto &[budget, args] :
       {std::pair<int, std::string>{4, MAX_TOKENS_4}, {10, MAX_TOKENS_10}}) {
    const std::string name = "julia2 budget " + std::to_string(budget);
    clean();
    run(name, set_max_tokens, args);
    int calls = 0;
    const DecisionReply r =
        call_until_done(mockIC, name, J2_INTENT, controller, 60, calls, budget);
    check(r.label == "Ok" && r.pending.empty() &&
              near(r, "intent", "track", 0.985, 0.03),
          name + ": " + r.err_text);
  }
  run("no budget again", set_max_tokens, MAX_TOKENS_0);

  // --- text that looks like the prompt's own layout stays in the state
  clean();
  {
    const DecisionReply r =
        call(mockIC, "julia2 tricky", J2_TRICKY, controller);
    check(r.label == "Ok" && near(r, "intent", "track", 0.959, 0.04),
          "julia2 tricky: differs from Julia-2's own runtime: " + r.err_text);
  }

  // --- special tokens in the text are parsed, as in Julia-2's own runtime; a
  //     Json state; the largest question, with a probability for each of its
  //     255 options (the original's best two are 0.037 and 0.033)
  {
    const DecisionReply r =
        call(mockIC, "julia2 special", J2_SPECIAL, controller);
    check(r.label == "Ok" && near(r, "intent", "track", 0.970, 0.03),
          "julia2 special: differs from Julia-2's own runtime: " + r.err_text);
    const DecisionReply j = call(mockIC, "julia2 json", J2_JSON, controller);
    check(j.label == "Ok" && near(j, "intent", "track", 0.973, 0.03),
          "julia2 json: differs from Julia-2's own runtime: " + j.err_text);
    run("load with -c 2048", load_model, LOAD_CTX_2048);
    const DecisionReply l = call(mockIC, "julia2 last", J2_LAST, controller);
    double sum = 0.0;
    for (const double p : l.p_probability)
      sum += p;
    std::vector<std::string> keys;
    for (int i = 0; i < 255; i++)
      keys.push_back(std::to_string(i));
    check(l.label == "Ok" && l.p_keys == keys && std::fabs(sum - 1.0) < 1e-6 &&
              near(l, "n", "25", 0.037, 0.02) &&
              near(l, "n", "254", 0.033, 0.02),
          "julia2 255 options: differs from Julia-2's own runtime: " +
              l.err_text);
  }

  // --- validation
  expect_error(mockIC, "julia2 256 options", J2_TOO_MANY, controller,
               "questions.n: too many options (256), this model supports at "
               "most 255");
  // llama.cpp rounds the context up to 256 tokens
  run("load with -c 128", load_model, LOAD_CTX_128);
  {
    const DecisionReply e =
        call(mockIC, "julia2 over ctx", J2_LONG, controller);
    check(e.label == "Err" &&
              e.err_text.find("are more than the loaded "
                              "--ctx-size (256)") != std::string::npos,
          "julia2 over ctx: got " + e.err_text);
  }
  run("load with -b 4", load_model, LOAD_BATCH_4);
  expect_error(mockIC, "julia2 batch 4", J2_INTENT, controller,
               "a Julia-2 decision model needs a --batch-size of at least 8");
  run("load with -np 2", load_model, LOAD_PARALLEL_2);
  expect_error(mockIC, "julia2 two sequences", J2_INTENT, controller,
               "a Julia-2 decision model needs one sequence: load it without "
               "--parallel / --kv-unified options");

  // --- Julia-2-Flash: the same type, 20 of the 24 layers
  if (std::filesystem::exists(model_flash)) {
    clean();
    run("load Julia-2-Flash", load_model, LOAD_FLASH);
    const DecisionReply r = call(mockIC, "julia2 flash", J2_SMALL, controller);
    check(r.label == "Ok" && r.pending.empty() &&
              near(r, "intent", "track", 0.987, 0.03) &&
              near(r, "late", "true", 0.880, 0.05),
          "julia2 flash: differs from its own runtime: " + r.err_text);
  } else {
    std::cout << "SKIP - test_decision_julia2: " << model_flash << " not found"
              << std::endl;
  }
  clean();

  if (g_failures > 0) {
    std::cout << "FAIL - test_decision_julia2: " << g_failures << " check(s)"
              << std::endl;
    exit(1);
  }
}
