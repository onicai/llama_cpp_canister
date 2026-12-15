#include <iostream>

#include "../src/health.h"
#include "../src/logs.h"
#include "../src/max_tokens.h"
#include "../src/model.h"
#include "../src/promptcache.h"
#include "../src/ready.h"
#include "../src/run.h"
#include "../src/upload.h"
#include "../src/whoami.h"

// The Mock IC
#include "mock_ic.h"

void test_tiny_stories(MockIC &mockIC) {

  // -----------------------------------------------------------------------------
  // Configs for the tests:

  // The pretend principals of the caller
  std::string my_principal{
      "expmt-gtxsw-inftj-ttabj-qhp5s-nozup-n3bbo-k7zvn-dg4he-knac3-lae"};
  std::string anonymous_principal{"2vxsx-fae"};

  bool silent_on_trap = true;

  // -----------------------------------------------------------------------------
  // Pause logging
  // '()' -> '(variant { Ok = record { status_code = 200 : nat16; } })'
  mockIC.run_test(std::string(__func__) + ": " + "log_pause", log_pause,
                  "4449444c0000",
                  "4449444c026b01bc8a01016c019aa1b2f90c7a010000c800",
                  silent_on_trap, my_principal);

  // -----------------------------------------------------------------------------
  // TinyStories models: text generation following a prompt
  std::vector<std::string> models = {"models/stories260Ktok512.gguf",
                                     "models/stories15Mtok4096.gguf"};

  for (const auto &model : models) {
    std::cout << "Loading & inferencing model: " << model << std::endl;

    std::string test_name;
    std::string candid_in;
    std::string candid_out;
    // -----------------------------------------------------------------------------
    // When running in a canister, first the `upload` endpoint will be called
    // We don't do that here, since after upload, it is just like reading from disk
    //
    // Call the load_model endpoint
    test_name = std::string(__func__) + ": " + "load_model - " + model;
    if (model == "models/stories260Ktok512.gguf") {
      // '(record { args = vec {"--model"; "models/stories260Ktok512.gguf";} })'
      candid_in =
          "4449444c026c01dd9ad28304016d71010002072d2d6d6f64656c1d6d6f64656c732f73746f726965733236304b746f6b3531322e67677566";
    } else if (
        model ==
        "models/stories15Mtok4096.gguf") { // '(record { args = vec {"--model"; "models/stories15Mtok4096.gguf";} })'
      candid_in =
          "4449444c026c01dd9ad28304016d71010002072d2d6d6f64656c1d6d6f64656c732f73746f7269657331354d746f6b343039362e67677566";
    }
    // '(variant { Ok = record { status_code = 200 : nat16; input=""; prompt_remaining=""; output="Model succesfully loaded into memory."; error=""; generated_eog=false : bool } })'
    candid_out =
        "4449444c026b01bc8a01016c06819e846471838fe5800671c897a79907719aa1b2f90c7adb92a2c90d71cdd9e6b30e7e010000254d6f64656c2073756363657366756c6c79206c6f6164656420696e746f206d656d6f72792e0000c8000000";

    mockIC.run_test(test_name, load_model, candid_in, candid_out,
                    silent_on_trap, my_principal);

    // -----------------------------------------------------------------------------
    // Set max tokens to avoid hitting IC's instructions limit

    test_name = std::string(__func__) + ": " + "set_max_tokens - " + model;
    // '(record { max_tokens_query = 50 : nat64; max_tokens_update = 50 : nat64 })'
    candid_in =
        "4449444c016c02deb5daad0478f3a29d8e0778010032000000000000003200000000000000";
    // '(variant { Ok = record { status_code = 200 : nat16; } })'
    candid_out = "4449444c026b01bc8a01016c019aa1b2f90c7a010000c800";

    mockIC.run_test(test_name, set_max_tokens, candid_in, candid_out,
                    silent_on_trap, my_principal);

    // -----------------------------------------------------------------------------
    // Get max tokens

    test_name = std::string(__func__) + ": " + "get_max_tokens - " + model;
    // '()'
    candid_in = "4449444c0000";
    // '(record { max_tokens_query = 50 : nat64; max_tokens_update = 50 : nat64;})'
    candid_out =
        "4449444c016c02deb5daad0478f3a29d8e0778010032000000000000003200000000000000";

    mockIC.run_test(test_name, get_max_tokens, candid_in, candid_out,
                    silent_on_trap, my_principal);

    // -----------------------------------------------------------------------------
    // Check readiness
    // '()' -> '(variant { Ok = record { status_code = 200 : nat16; } })'
    mockIC.run_test(std::string(__func__) + ": " + "ready OK - " + model, ready,
                    "4449444c0000",
                    "4449444c026b01bc8a01016c019aa1b2f90c7a010000c800",
                    silent_on_trap, anonymous_principal);

    // Let's have two chats with this model
    for (int i = 0; i < 2; ++i) {

      if (i == 0) {
        // First chat with this model
        // -----------------------------------------------------------------------------
        // Remove the prompt-cache file if it exists
        // '(record { args = vec {"--prompt-cache"; "prompt.cache"} })' ->
        // '(variant { Ok = record { status_code = 200 : nat16; output = "Cache file .canister_cache/expmt-gtxsw-inftj-ttabj-qhp5s-nozup-n3bbo-k7zvn-dg4he-knac3-lae/sessions/prompt.cache deleted successfully"; input = ""; error=""; prompt_remaining=""; generated_eog=false : bool } })'
        mockIC.run_test(
            std::string(__func__) + ": " + "remove_prompt_cache " + model,
            remove_prompt_cache,
            "4449444c026c01dd9ad28304016d710100020e2d2d70726f6d70742d63616368650c70726f6d70742e6361636865",
            "", silent_on_trap, my_principal);

        // -----------------------------------------------------------------------------
        // Without log file & deterministic (temp=0)
        // Start a new chat
        // '(record { args = vec {"--prompt-cache"; "prompt.cache"} })' ->
        // '(variant { Ok = record { status_code = 200 : nat16; output = "Ready to start a new chat for cache file .canister_cache/expmt-gtxsw-inftj-ttabj-qhp5s-nozup-n3bbo-k7zvn-dg4he-knac3-lae/sessions/prompt.cache"; input = ""; error=""; prompt_remaining=""; generated_eog=false : bool } })'
        mockIC.run_test(
            std::string(__func__) + ": " + "new_chat " + std::to_string(i) +
                " - " + model,
            new_chat,
            "4449444c026c01dd9ad28304016d710100020e2d2d70726f6d70742d63616368650c70726f6d70742e6361636865",
            "4449444c026b01bc8a01016c06819e846471838fe5800671c897a79907719aa1b2f90c7adb92a2c90d71cdd9e6b30e7e0100008e01526561647920746f2073746172742061206e6577206368617420666f722063616368652066696c65202e63616e69737465725f63616368652f6578706d742d67747873772d696e66746a2d747461626a2d71687035732d6e6f7a75702d6e3362626f2d6b377a766e2d64673468652d6b6e6163332d6c61652f73657373696f6e732f70726f6d70742e63616368650000c8000000",
            silent_on_trap, my_principal);

        // -----------------------------------------------------------------------------
        // Generate tokens from prompt while saving everything to cache,
        // without re-reading the model !
        // '(record { args = vec {"--prompt-cache"; "prompt.cache"; "--prompt-cache-all"; "--samplers"; "temperature"; "--temp"; "0.0"; "-n"; "3"; "-p"; "Joe loves writing stories"} })'
        // -> ...
        if (model == "models/stories260Ktok512.gguf") {
          candid_out =
              "4449444c036b01bc8a01016c0b84d28e1702819e846471db92ea8f0502838fe5800671c897a7990771bbb1bbe20802fde19a880c029aa1b2f90c7adb92a2c90d71cdd9e6b30e7efba3dbe30e026e78010000011000000000000000072e204865206c6901030000000000000021204a6f65206c6f7665732077726974696e672073746f726965732e204865206c6900010000000000000000010000000000000000c8000000011000000000000000";
        } else {
          candid_out =
              "4449444c036b01bc8a01016c0b84d28e1702819e846471db92ea8f0502838fe5800671c897a7990771bbb1bbe20802fde19a880c029aa1b2f90c7adb92a2c90d71cdd9e6b30e7efba3dbe30e026e78010000010600000000000000082e2048652068617301030000000000000022204a6f65206c6f7665732077726974696e672073746f726965732e2048652068617300010000000000000000010000000000000000c8000000010600000000000000";
        }
        mockIC.run_test(
            std::string(__func__) + ": " + "run_update for chat " +
                std::to_string(i) + " - " + model,
            run_update,
            "4449444c026c01dd9ad28304016d7101000b0e2d2d70726f6d70742d63616368650c70726f6d70742e6361636865122d2d70726f6d70742d63616368652d616c6c0a2d2d73616d706c6572730b74656d7065726174757265062d2d74656d7003302e30022d6e0133022d70194a6f65206c6f7665732077726974696e672073746f72696573",
            candid_out, silent_on_trap, my_principal);

        // -----------------------------------------------------------------------------
        // Continue generating tokens while using & saving the cache, without re-reading the model
        // '(record { args = vec {"--prompt-cache"; "prompt.cache"; "--prompt-cache-all"; "--samplers"; "temperature"; "--temp"; "0.0"; "-n"; "3"; "-p"; ""} })' ->
        // -> ...
        if (model == "models/stories260Ktok512.gguf") {
          candid_out =
              "4449444c036b01bc8a01016c0b84d28e1702819e846471db92ea8f0502838fe5800671c897a7990771bbb1bbe20802fde19a880c029aa1b2f90c7adb92a2c90d71cdd9e6b30e7efba3dbe30e026e780100000113000000000000000b6b656420746f20706c61790103000000000000002c204a6f65206c6f7665732077726974696e672073746f726965732e204865206c696b656420746f20706c617900010000000000000000011300000000000000c8000000010000000000000000";
        } else {
          candid_out =
              "4449444c036b01bc8a01016c0b84d28e1702819e846471db92ea8f0502838fe5800671c897a7990771bbb1bbe20802fde19a880c029aa1b2f90c7adb92a2c90d71cdd9e6b30e7efba3dbe30e026e780100000109000000000000000f2061207370656369616c20626f6f6b01030000000000000031204a6f65206c6f7665732077726974696e672073746f726965732e204865206861732061207370656369616c20626f6f6b00010000000000000000010900000000000000c8000000010000000000000000";
        }
        mockIC.run_test(
            std::string(__func__) + ": " + "run_update for chat " +
                std::to_string(i) + " continued - " + model,
            run_update,
            "4449444c026c01dd9ad28304016d7101000b0e2d2d70726f6d70742d63616368650c70726f6d70742e6361636865122d2d70726f6d70742d63616368652d616c6c0a2d2d73616d706c6572730b74656d7065726174757265062d2d74656d7003302e30022d6e0133022d7000",
            candid_out, silent_on_trap, my_principal);

      } else {
        // Second chat with this model
        // -----------------------------------------------------------------------------
        // copy "prompt.cache" file to "prompt-save.cache"
        // '(record { from = "prompt.cache"; to = "prompt-save.cache" })' ->
        // '(variant { Ok = record { status_code = 200 : nat16; } })'
        mockIC.run_test(
            std::string(__func__) + ": " + "copy_prompt_cache " + model,
            copy_prompt_cache,
            "4449444c016c02fbca0171eaca8a9e047101001170726f6d70742d736176652e63616368650c70726f6d70742e6361636865",
            "4449444c026b01bc8a01016c019aa1b2f90c7a010000c800", silent_on_trap,
            my_principal);
        // -----------------------------------------------------------------------------
        // Remove "prompt.cache" file
        // '(record { args = vec {"--prompt-cache"; "prompt.cache"} })' ->
        // '(variant { Ok = record { status_code = 200 : nat16; output = "Cache file .canister_cache/expmt-gtxsw-inftj-ttabj-qhp5s-nozup-n3bbo-k7zvn-dg4he-knac3-lae/sessions/prompt.cache deleted successfully"; input = ""; error=""; prompt_remaining=""; generated_eog=false : bool } })'
        mockIC.run_test(
            std::string(__func__) + ": " + "remove_prompt_cache " + model,
            remove_prompt_cache,
            "4449444c026c01dd9ad28304016d710100020e2d2d70726f6d70742d63616368650c70726f6d70742e6361636865",
            "4449444c026b01bc8a01016c06819e846471838fe5800671c897a79907719aa1b2f90c7adb92a2c90d71cdd9e6b30e7e010000850143616368652066696c65202e63616e69737465725f63616368652f6578706d742d67747873772d696e66746a2d747461626a2d71687035732d6e6f7a75702d6e3362626f2d6b377a766e2d64673468652d6b6e6163332d6c61652f73657373696f6e732f70726f6d70742e63616368652064656c65746564207375636365737366756c6c790000c8000000",
            silent_on_trap, my_principal);
        // -----------------------------------------------------------------------------
        // copy "prompt-save.cache" file back to "prompt.cache"
        // '(record { from = "prompt-save.cache"; to = "prompt.cache" })' ->
        // '(variant { Ok = record { status_code = 200 : nat16; } })'
        mockIC.run_test(
            std::string(__func__) + ": " + "copy_prompt_cache restore" + model,
            copy_prompt_cache,
            "4449444c016c02fbca0171eaca8a9e047101000c70726f6d70742e63616368651170726f6d70742d736176652e6361636865",
            "4449444c026b01bc8a01016c019aa1b2f90c7a010000c800", silent_on_trap,
            my_principal);
        // -----------------------------------------------------------------------------
        // Remove "prompt-save.cache" file
        // '(record { args = vec {"--prompt-cache"; "prompt-save.cache"} })' ->
        // '(variant { Ok = record { status_code = 200 : nat16; output = "Cache file .canister_cache/expmt-gtxsw-inftj-ttabj-qhp5s-nozup-n3bbo-k7zvn-dg4he-knac3-lae/sessions/prompt-save.cache deleted successfully"; input = ""; error=""; prompt_remaining=""; generated_eog=false : bool } })'
        mockIC.run_test(
            std::string(__func__) + ": " +
                "remove_prompt_cache prompt-save.cache " + model,
            remove_prompt_cache,
            "4449444c026c01dd9ad28304016d710100020e2d2d70726f6d70742d63616368651170726f6d70742d736176652e6361636865",
            "", silent_on_trap, my_principal);
        // -----------------------------------------------------------------------------
        // With log file
        // Start a new chat, re-using the cache
        // '(record { args = vec {"--log-file"; "main.log"; "--prompt-cache"; "prompt.cache"} })' ->
        // '(variant { Ok = record { status_code = 200 : nat16; output = "Ready to start a new chat for cache file .canister_cache/expmt-gtxsw-inftj-ttabj-qhp5s-nozup-n3bbo-k7zvn-dg4he-knac3-lae/sessions/prompt.cache"; input = ""; error=""; prompt_remaining=""; generated_eog=false : bool } })'
        mockIC.run_test(
            std::string(__func__) + ": " + "new_chat " + std::to_string(i) +
                " - " + model,
            new_chat,
            "4449444c026c01dd9ad28304016d710100040a2d2d6c6f672d66696c65086d61696e2e6c6f670e2d2d70726f6d70742d63616368650c70726f6d70742e6361636865",
            "4449444c026b01bc8a01016c06819e846471838fe5800671c897a79907719aa1b2f90c7adb92a2c90d71cdd9e6b30e7e0100008e01526561647920746f2073746172742061206e6577206368617420666f722063616368652066696c65202e63616e69737465725f63616368652f6578706d742d67747873772d696e66746a2d747461626a2d71687035732d6e6f7a75702d6e3362626f2d6b377a766e2d64673468652d6b6e6163332d6c61652f73657373696f6e732f70726f6d70742e63616368650000c8000000",
            silent_on_trap, my_principal);

        // -----------------------------------------------------------------------------
        // Generate tokens from prompt while saving everything to cache,
        // without re-reading the model !
        // '(record { args = vec {"--log-file"; "main.log"; "--prompt-cache"; "prompt.cache"; "--prompt-cache-all"; "--samplers"; "temperature"; "--temp"; "0.0"; "-n"; "3"; "-p"; "Joe loves writing stories"} })'
        // -> ...
        if (model == "models/stories260Ktok512.gguf") {
          candid_out =
              "4449444c036b01bc8a01016c0b84d28e1702819e846471db92ea8f0502838fe5800671c897a7990771bbb1bbe20802fde19a880c029aa1b2f90c7adb92a2c90d71cdd9e6b30e7efba3dbe30e026e78010000011000000000000000072e204865206c6901030000000000000021204a6f65206c6f7665732077726974696e672073746f726965732e204865206c6900010000000000000000011000000000000000c8000000010000000000000000";
        } else {
          candid_out =
              "4449444c036b01bc8a01016c0b84d28e1702819e846471db92ea8f0502838fe5800671c897a7990771bbb1bbe20802fde19a880c029aa1b2f90c7adb92a2c90d71cdd9e6b30e7efba3dbe30e026e78010000010600000000000000082e2048652068617301030000000000000022204a6f65206c6f7665732077726974696e672073746f726965732e2048652068617300010000000000000000010600000000000000c8000000010000000000000000";
        }
        mockIC.run_test(
            std::string(__func__) + ": " + "run_update for chat " +
                std::to_string(i) + " - " + model,
            run_update,
            "4449444c026c01dd9ad28304016d7101000d0a2d2d6c6f672d66696c65086d61696e2e6c6f670e2d2d70726f6d70742d63616368650c70726f6d70742e6361636865122d2d70726f6d70742d63616368652d616c6c0a2d2d73616d706c6572730b74656d7065726174757265062d2d74656d7003302e30022d6e0133022d70194a6f65206c6f7665732077726974696e672073746f72696573",
            candid_out, silent_on_trap, my_principal);

        // -----------------------------------------------------------------------------
        // Continue generating tokens while using & saving the cache, without re-reading the model
        // '(record { args = vec {"--log-file"; "main.log"; "--prompt-cache"; "prompt.cache"; "--prompt-cache-all"; "--samplers"; "temperature"; "--temp"; "0.0"; "-n"; "3"; "-p"; ""} })' ->
        // -> ...
        if (model == "models/stories260Ktok512.gguf") {
          candid_out =
              "4449444c036b01bc8a01016c0b84d28e1702819e846471db92ea8f0502838fe5800671c897a7990771bbb1bbe20802fde19a880c029aa1b2f90c7adb92a2c90d71cdd9e6b30e7efba3dbe30e026e780100000113000000000000000b6b656420746f20706c61790103000000000000002c204a6f65206c6f7665732077726974696e672073746f726965732e204865206c696b656420746f20706c617900010000000000000000011300000000000000c8000000010000000000000000";
        } else {
          candid_out =
              "4449444c036b01bc8a01016c0b84d28e1702819e846471db92ea8f0502838fe5800671c897a7990771bbb1bbe20802fde19a880c029aa1b2f90c7adb92a2c90d71cdd9e6b30e7efba3dbe30e026e780100000109000000000000000f2061207370656369616c20626f6f6b01030000000000000031204a6f65206c6f7665732077726974696e672073746f726965732e204865206861732061207370656369616c20626f6f6b00010000000000000000010900000000000000c8000000010000000000000000";
        }
        mockIC.run_test(
            std::string(__func__) + ": " + "run_update for chat " +
                std::to_string(i) + " continued - " + model,
            run_update,
            "4449444c026c01dd9ad28304016d7101000d0a2d2d6c6f672d66696c65086d61696e2e6c6f670e2d2d70726f6d70742d63616368650c70726f6d70742e6361636865122d2d70726f6d70742d63616368652d616c6c0a2d2d73616d706c6572730b74656d7065726174757265062d2d74656d7003302e30022d6e0133022d7000",
            candid_out, silent_on_trap, my_principal);

        // -----------------------------------------------------------------------------
        // Remove the prompt-cache files
        // '(record { args = vec {"--prompt-cache"; "prompt.cache"} })' ->
        // '(variant { Ok = record { status_code = 200 : nat16; output = "Cache file .canister_cache/expmt-gtxsw-inftj-ttabj-qhp5s-nozup-n3bbo-k7zvn-dg4he-knac3-lae/sessions/prompt.cache deleted successfully"; input = ""; error=""; prompt_remaining=""; generated_eog=false : bool } })'
        mockIC.run_test(
            std::string(__func__) + ": " + "remove_prompt_cache " +
                std::to_string(i) + " - " + model,
            remove_prompt_cache,
            "4449444c026c01dd9ad28304016d710100020e2d2d70726f6d70742d63616368650c70726f6d70742e6361636865",
            "4449444c026b01bc8a01016c06819e846471838fe5800671c897a79907719aa1b2f90c7adb92a2c90d71cdd9e6b30e7e010000850143616368652066696c65202e63616e69737465725f63616368652f6578706d742d67747873772d696e66746a2d747461626a2d71687035732d6e6f7a75702d6e3362626f2d6b377a766e2d64673468652d6b6e6163332d6c61652f73657373696f6e732f70726f6d70742e63616368652064656c65746564207375636365737366756c6c790000c8000000",
            silent_on_trap, my_principal);

        // -----------------------------------------------------------------------------
        // Remove the log-file file if it exists
        // '(record { args = vec {"--log-file"; "main.log"} })' ->
        // '(variant { Ok = record { status_code = 200 : nat16; output = "Successfully removed log file: main.log"; input = ""; error=""; prompt_remaining=""; generated_eog=false : bool } })'
        mockIC.run_test(
            std::string(__func__) + ": " + "remove_log_file " + model,
            remove_log_file,
            "4449444c026c01dd9ad28304016d710100020a2d2d6c6f672d66696c65086d61696e2e6c6f67",
            "4449444c026b01bc8a01016c06819e846471838fe5800671c897a79907719aa1b2f90c7adb92a2c90d71cdd9e6b30e7e010000275375636365737366756c6c792072656d6f766564206c6f672066696c653a206d61696e2e6c6f670000c8000000",
            silent_on_trap, my_principal);
      }
    }
  }

  // -----------------------------------------------------------------------------
  // Sampling arguments that common_sampler_init throws on: the canister checks
  // them first and returns an Err, since on the IC a throw traps.
  {
    // '(record { args = vec {"--model"; "models/stories260Ktok512.gguf"} })'
    mockIC.run_test(
        std::string(__func__) + ": sampling args - load stories260K",
        load_model,
        "4449444c026c01dd9ad28304016d71010002072d2d6d6f64656c1d6d6f64656c732f73746f726965733236304b746f6b3531322e67677566",
        "", silent_on_trap, my_principal);

    // '(record { args = vec {"--prompt-cache"; "grammar.cache"} })'
    const std::string new_chat_in =
        "4449444c026c01dd9ad28304016d710100020e2d2d70726f6d70742d63616368650d6772616d6d61722e6361636865";

    auto to_hex = [](const std::string &text) {
      static const char *digits = "0123456789abcdef";
      std::string hex;
      for (unsigned char c : text) {
        hex += digits[c >> 4];
        hex += digits[c & 0xf];
      }
      return hex;
    };

    auto expect_run_err = [&](const std::string &name, const std::string &in,
                              const std::string &message) {
      mockIC.run_test(std::string(__func__) + ": sampling args - new_chat " +
                          name,
                      new_chat, new_chat_in, "", silent_on_trap, my_principal);
      std::string out;
      mockIC.run_test(std::string(__func__) + ": sampling args - " + name,
                      run_update, in, "", silent_on_trap, my_principal, &out);
      if (out.find(to_hex(message)) == std::string::npos) {
        std::cout << "FAIL - test_tiny_stories: sampling args - " << name
                  << ": expected the Err '" << message << "'" << std::endl;
        std::exit(1);
      }
    };

    // --grammar 'root ::= root "a"' (left recursion)
    expect_run_err(
        "left-recursive grammar",
        "4449444c026c01dd9ad28304016d710100080e2d2d70726f6d70742d63616368650d6772616d6d61722e6361636865092d2d6772616d6d617211726f6f74203a3a3d20726f6f7420226122022d70024869022d6e0138",
        "failed to parse grammar");
    // --grammar 'root ::= "a"' -l 2-inf (token 2 is the EOS of stories260K)
    expect_run_err(
        "EOG banned with a grammar",
        "4449444c026c01dd9ad28304016d7101000a0e2d2d70726f6d70742d63616368650d6772616d6d61722e6361636865092d2d6772616d6d61720c726f6f74203a3a3d20226122022d6c05322d696e66022d70024869022d6e0138",
        "EOG tokens cannot be banned when a grammar is set");
    // --grammar '%llguidance {}'
    expect_run_err(
        "llguidance grammar",
        "4449444c026c01dd9ad28304016d710100080e2d2d70726f6d70742d63616368650d6772616d6d61722e6361636865092d2d6772616d6d61720e256c6c67756964616e6365207b7d022d70024869022d6e0138",
        "failed to parse grammar: llguidance is not enabled");

    // --model in the same call: the model is loaded (re-loaded) by this call,
    // and common_init_from_params must not trap on the grammar either
    expect_run_err(
        "left-recursive grammar with --model",
        "4449444c026c01dd9ad28304016d7101000a072d2d6d6f64656c1d6d6f64656c732f73746f726965733236304b746f6b3531322e676775660e2d2d70726f6d70742d63616368650d6772616d6d61722e6361636865092d2d6772616d6d617211726f6f74203a3a3d20726f6f7420226122022d70024869022d6e0138",
        "failed to parse grammar");
    // -j '{"type":"string"}' -l 2-inf: a JSON schema is a grammar too
    expect_run_err(
        "EOG banned with a JSON schema",
        "4449444c026c01dd9ad28304016d7101000a0e2d2d70726f6d70742d63616368650d6772616d6d61722e6361636865022d6a117b2274797065223a22737472696e67227d022d6c05322d696e66022d70024869022d6e0138",
        "EOG tokens cannot be banned when a grammar is set");

    // Arguments the checks must let through: no Err message in the reply
    auto expect_run_no_err = [&](const std::string &name,
                                 const std::string &in) {
      mockIC.run_test(std::string(__func__) + ": sampling args - new_chat " +
                          name,
                      new_chat, new_chat_in, "", silent_on_trap, my_principal);
      std::string out;
      mockIC.run_test(std::string(__func__) + ": sampling args - " + name,
                      run_update, in, "", silent_on_trap, my_principal, &out);
      for (const std::string message :
           {"failed to parse grammar", "EOG tokens cannot be banned"}) {
        if (out.find(to_hex(message)) != std::string::npos) {
          std::cout << "FAIL - test_tiny_stories: sampling args - " << name
                    << ": unexpected Err '" << message << "'" << std::endl;
          std::exit(1);
        }
      }
    };
    // -l 2-inf without a grammar
    expect_run_no_err(
        "EOG banned without a grammar",
        "4449444c026c01dd9ad28304016d710100080e2d2d70726f6d70742d63616368650d6772616d6d61722e6361636865022d6c05322d696e66022d70024869022d6e0138");
    // -j '{"type":"string"}' --temp 0
    expect_run_no_err(
        "valid JSON schema",
        "4449444c026c01dd9ad28304016d7101000a0e2d2d70726f6d70742d63616368650d6772616d6d61722e6361636865022d6a117b2274797065223a22737472696e67227d062d2d74656d700130022d70024869022d6e0138");

    // A valid grammar still generates: --grammar 'root ::= "Once upon a time"'
    mockIC.run_test(std::string(__func__) + ": sampling args - new_chat valid",
                    new_chat, new_chat_in, "", silent_on_trap, my_principal);
    mockIC.run_test(
        std::string(__func__) + ": sampling args - valid grammar", run_update,
        "4449444c026c01dd9ad28304016d7101000a0e2d2d70726f6d70742d63616368650d6772616d6d61722e6361636865092d2d6772616d6d61721b726f6f74203a3a3d20224f6e63652075706f6e20612074696d6522062d2d74656d700130022d70024869022d6e0138",
        "", silent_on_trap, my_principal);
  }

  // -----------------------------------------------------------------------------
  // Resume logging
  // '()' -> '(variant { Ok = record { status_code = 200 : nat16; } })'
  mockIC.run_test(std::string(__func__) + ": " + "log_resume", log_resume,
                  "4449444c0000",
                  "4449444c026b01bc8a01016c019aa1b2f90c7a010000c800",
                  silent_on_trap, my_principal);
}