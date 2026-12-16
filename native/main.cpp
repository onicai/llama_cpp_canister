// Main entry point for a native debug executable.
// Build it with: `icpp build-native` from the parent folder where 'icpp.toml' resides

#include "main.h"
#include "test_admin_rbac.h"
#include "test_alternating_sessions.h"
#include "test_cache_cleanup.h"
#include "test_canister_functions.h"
#include "test_classify.h"
#include "test_cycle_balance.h"
#include "test_decision.h"
#include "test_files.h"
#include "test_memory_status.h"
#include "test_prompt_cache_format.h"
#include "test_qwen2.h"
#include "test_qwen3.h"
#include "test_run_update_full.h"
#include "test_settings.h"
#include "test_tiny_stories.h"
#include "test_utf8.h"

#include <iostream>

#include "../src/auth.h"
#include "../src/files.h"
#include "../src/health.h"
#include "../src/logs.h"
#include "../src/model.h"
#include "../src/ready.h"
#include "../src/run.h"
#include "../src/upload.h"
#include "../src/whoami.h"

// The Mock IC
#include "mock_ic.h"

int main() {
  bool exit_on_fail = true;
  MockIC mockIC(exit_on_fail);

  test_admin_rbac(mockIC);
  test_cache_cleanup(mockIC);
  test_canister_functions(mockIC);
  test_cycle_balance(mockIC);
  test_settings(mockIC);
  test_memory_status(mockIC);
  test_files(mockIC);
  test_decision(mockIC);
  test_decision_kev(mockIC);
  test_decision_julia2(mockIC);
  test_classify(mockIC);
  test_tiny_stories(mockIC);
  test_alternating_sessions(mockIC);
  test_run_update_full(mockIC);
  test_prompt_cache_format(mockIC);
  test_prompt_cache_restore(mockIC);
  test_admin_options(mockIC);
  test_qwen2(mockIC);
  test_qwen3(mockIC);
  test_utf8(mockIC);

  // returns 1 if any tests failed
  return mockIC.test_summary();
}