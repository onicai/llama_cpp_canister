"""Test canister

First deploy the canister:
$ icpp build-wasm
$ icp deploy -e local -y

Then upload the model:
$ python -m scripts.upload --network local --canister llama_cpp --canister-filename models/tiny.gguf --filetype gguf models/stories260Ktok512.gguf

Then run the tests for this model::
$ pytest -vv --network local --identity "$(icp identity default)" test/test_tiny_stories.py

To run it against a deployment to the IC, just replace `local` with `production` in the commands above.

"""
# pylint: disable=missing-function-docstring, unused-import, wildcard-import, unused-wildcard-import, line-too-long

import re
from pathlib import Path
from typing import Dict
import pytest
from .candid_compat import (
    call_canister_api,
    dict_to_candid_text,
    norm,
    strip_token_accounting,
)
import inspect

# Path to the icp.yaml file
ICP_YAML_PATH = Path(__file__).parent / "../icp.yaml"

# Canister in the icp.yaml file we want to test
CANISTER_NAME = "llama_cpp"

# Helper function to get the current function name
def current_func_name():
    frame_info = inspect.stack()[1]
    # In Python 3.11+, frame_info has a 'function' attribute
    if hasattr(frame_info, "function"):
        return frame_info.function
    # In older versions (3.8–3.10), use co_name
    return frame_info.frame.f_code.co_name

PRINT_RESPONSE = True

def test__chats_resume(network: str) -> None:
    response = call_canister_api(
        icp_yaml_path=ICP_YAML_PATH,
        canister_name=CANISTER_NAME,
        canister_method="chats_resume",
        canister_argument='()',
        network=network,
    )
    if PRINT_RESPONSE:
        print(f"{current_func_name()}: response: {response}")
    expected_response = '(variant { Ok = record { status_code = 200 : nat16;} })'
    assert response == norm(expected_response)

def test__log_pause(network: str) -> None:
    response = call_canister_api(
        icp_yaml_path=ICP_YAML_PATH,
        canister_name=CANISTER_NAME,
        canister_method="log_pause",
        canister_argument='()',
        network=network,
    )
    if PRINT_RESPONSE:
        print(f"{current_func_name()}: response: {response}")
    expected_response = '(variant { Ok = record { status_code = 200 : nat16;} })'
    assert response == norm(expected_response)

def test__load_model(network: str) -> None:
    response = call_canister_api(
        icp_yaml_path=ICP_YAML_PATH,
        canister_name=CANISTER_NAME,
        canister_method="load_model",
        canister_argument='(record { args = vec {"--model"; "models/tiny.gguf";} })',
        network=network,
    )
    if PRINT_RESPONSE:
        print(f"{current_func_name()}: response: {response}")
    assert "(variant { Ok" in response

def test__uploaded_file_details(network: str) -> None:
    response = call_canister_api(
        icp_yaml_path=ICP_YAML_PATH,
        canister_name=CANISTER_NAME,
        canister_method="uploaded_file_details",
        canister_argument='(record { filename = "models/tiny.gguf" })',
        network=network,
    )
    if PRINT_RESPONSE:
        print(f"{current_func_name()}: response: {response}")
    expected_response = '(variant { Ok = record { filename = "models/tiny.gguf"; filesize = 1_185_376 : nat64; filesha256 = "047bf46455a544931cff6fef14d7910154c56afbc23ab1c5e56a72e69912c04b";} })'
    assert response == norm(expected_response)

def test__set_max_tokens(network: str) -> None:
    response = call_canister_api(
        icp_yaml_path=ICP_YAML_PATH,
        canister_name=CANISTER_NAME,
        canister_method="set_max_tokens",
        canister_argument='(record { max_tokens_query = 5 : nat64; max_tokens_update = 5 : nat64 })',
        network=network,
    )
    if PRINT_RESPONSE:
        print(f"{current_func_name()}: response: {response}")
    assert "(variant { Ok" in response

def test__get_max_tokens(network: str) -> None:
    response = call_canister_api(
        icp_yaml_path=ICP_YAML_PATH,
        canister_name=CANISTER_NAME,
        canister_method="get_max_tokens",
        canister_argument='()',
        network=network,
    )
    if PRINT_RESPONSE:
        print(f"{current_func_name()}: response: {response}")
    expected_response = '(record { max_tokens_query = 5 : nat64; max_tokens_update = 5 : nat64;})'
    assert response == norm(expected_response)

def test__ready(network: str) -> None:
    response = call_canister_api(
        icp_yaml_path=ICP_YAML_PATH,
        canister_name=CANISTER_NAME,
        canister_method="ready",
        canister_argument="()",
        network=network,
    )
    if PRINT_RESPONSE:
        print(f"{current_func_name()}: response: {response}")
    expected_response = '(variant { Ok = record { status_code = 200 : nat16;} })'
    assert response == norm(expected_response)

def test__remove_prompt_cache_1(network: str) -> None:
    response = call_canister_api(
        icp_yaml_path=ICP_YAML_PATH,
        canister_name=CANISTER_NAME,
        canister_method="remove_prompt_cache",
        canister_argument='(record { args = vec {"--prompt-cache"; "prompt.cache"} })',
        network=network,
    )
    if PRINT_RESPONSE:
        print(f"{current_func_name()}: response: {response}")
    assert "(variant { Ok" in response

def test__new_chat_err(identity_anonymous: Dict[str, str], network: str) -> None:
    # double check the identity_anonymous fixture worked
    assert identity_anonymous["identity"] == "anonymous"
    assert identity_anonymous["principal"] == "2vxsx-fae"

    response = call_canister_api(
        icp_yaml_path=ICP_YAML_PATH,
        canister_name=CANISTER_NAME,
        canister_method="new_chat",
        canister_argument='(record { args = vec {"--prompt-cache"; "prompt.cache"} })',
        network=network,
    )
    if PRINT_RESPONSE:
        print(f"{current_func_name()}: response: {response}")
    assert "(variant { Err" in response

def test__new_chat_1(network: str) -> None:
    response = call_canister_api(
        icp_yaml_path=ICP_YAML_PATH,
        canister_name=CANISTER_NAME,
        canister_method="new_chat",
        canister_argument='(record { args = vec {"--prompt-cache"; "prompt.cache"} })',
        network=network,
    )
    if PRINT_RESPONSE:
        print(f"{current_func_name()}: response: {response}")
    assert "(variant { Ok" in response

def test__run_update_err(identity_anonymous: Dict[str, str], network: str) -> None:
    # double check the identity_anonymous fixture worked
    assert identity_anonymous["identity"] == "anonymous"
    assert identity_anonymous["principal"] == "2vxsx-fae"

    response = call_canister_api(
        icp_yaml_path=ICP_YAML_PATH,
        canister_name=CANISTER_NAME,
        canister_method="run_update",
        canister_argument='(record { args = vec {"--prompt-cache"; "prompt.cache"; "--prompt-cache-all"; "--samplers"; "temperature"; "--temp"; "0.0"; "-n"; "3"; "-p"; "Joe loves writing stories"} })',
        network=network,
    )
    if PRINT_RESPONSE:
        print(f"{current_func_name()}: response: {response}")
    assert "(variant { Err" in response

def test__run_update_1(network: str) -> None:
    response = call_canister_api(
        icp_yaml_path=ICP_YAML_PATH,
        canister_name=CANISTER_NAME,
        canister_method="run_update",
        canister_argument='(record { args = vec {"--prompt-cache"; "prompt.cache"; "--prompt-cache-all"; "--samplers"; "temperature"; "--temp"; "0.0"; "-n"; "3"; "-p"; "Joe loves writing stories"} })',
        network=network,
    )
    if PRINT_RESPONSE:
        print(f"{current_func_name()}: response: {response}")
    expected_response = '(variant { Ok = record { output = ""; conversation = " Joe"; error = ""; status_code = 200 : nat16; prompt_remaining = " loves writing stories"; generated_eog = false;} })'
    assert strip_token_accounting(response) == norm(expected_response)

def test__copy_prompt_cache_save(network: str) -> None:
    response = call_canister_api(
        icp_yaml_path=ICP_YAML_PATH,
        canister_name=CANISTER_NAME,
        canister_method="copy_prompt_cache",
        canister_argument='(record { from = "prompt.cache"; to = "prompt-save.cache"} )',
        network=network,
    )
    if PRINT_RESPONSE:
        print(f"{current_func_name()}: response: {response}")
    assert "(variant { Ok" in response

def test__run_update_2(network: str) -> None:
    response = call_canister_api(
        icp_yaml_path=ICP_YAML_PATH,
        canister_name=CANISTER_NAME,
        canister_method="run_update",
        canister_argument='(record { args = vec {"--prompt-cache"; "prompt.cache"; "--prompt-cache-all"; "--samplers"; "temperature"; "--temp"; "0.0"; "-n"; "3"; "-p"; "Joe loves writing stories"} })',
        network=network,
    )
    if PRINT_RESPONSE:
        print(f"{current_func_name()}: response: {response}")
    expected_response = '(variant { Ok = record { output = ""; conversation = " Joe loves wr"; error = ""; status_code = 200 : nat16; prompt_remaining = "iting stories"; generated_eog = false;} })'
    assert strip_token_accounting(response) == norm(expected_response)

def test__run_update_3(network: str) -> None:
    response = call_canister_api(
        icp_yaml_path=ICP_YAML_PATH,
        canister_name=CANISTER_NAME,
        canister_method="run_update",
        canister_argument='(record { args = vec {"--prompt-cache"; "prompt.cache"; "--prompt-cache-all"; "--samplers"; "temperature"; "--temp"; "0.0"; "-n"; "3"; "-p"; "Joe loves writing stories"} })',
        network=network,
    )
    if PRINT_RESPONSE:
        print(f"{current_func_name()}: response: {response}")
    expected_response = '(variant { Ok = record { output = ""; conversation = " Joe loves writing stori"; error = ""; status_code = 200 : nat16; prompt_remaining = "es"; generated_eog = false;} })'
    assert strip_token_accounting(response) == norm(expected_response)

def test__run_update_4(network: str) -> None:
    response = call_canister_api(
        icp_yaml_path=ICP_YAML_PATH,
        canister_name=CANISTER_NAME,
        canister_method="run_update",
        canister_argument='(record { args = vec {"--prompt-cache"; "prompt.cache"; "--prompt-cache-all"; "--samplers"; "temperature"; "--temp"; "0.0"; "-n"; "3"; "-p"; "Joe loves writing stories"} })',
        network=network,
    )
    if PRINT_RESPONSE:
        print(f"{current_func_name()}: response: {response}")
    expected_response = '(variant { Ok = record { output = ". He li"; conversation = " Joe loves writing stories. He li"; error = ""; status_code = 200 : nat16; prompt_remaining = ""; generated_eog = false;} })'
    assert strip_token_accounting(response) == norm(expected_response)

def test__run_update_5(network: str) -> None:
    response = call_canister_api(
        icp_yaml_path=ICP_YAML_PATH,
        canister_name=CANISTER_NAME,
        canister_method="run_update",
        canister_argument='(record { args = vec {"--prompt-cache"; "prompt.cache"; "--prompt-cache-all"; "--samplers"; "temperature"; "--temp"; "0.0"; "-n"; "3"; "-p"; ""} })',
        network=network,
    )
    if PRINT_RESPONSE:
        print(f"{current_func_name()}: response: {response}")
    expected_response = '(variant { Ok = record { output = "ked to play"; conversation = " Joe loves writing stories. He liked to play"; error = ""; status_code = 200 : nat16; prompt_remaining = ""; generated_eog = false;} })'
    assert strip_token_accounting(response) == norm(expected_response)

def test__get_chats_ok(network: str) -> None:
    response = call_canister_api(
        icp_yaml_path=ICP_YAML_PATH,
        canister_name=CANISTER_NAME,
        canister_method="get_chats",
        canister_argument='()',
        network=network,
    )
    if PRINT_RESPONSE:
        print(f"{current_func_name()}: response: {response}")
    assert 'Ok' in response


def test__get_chats_decodes_saved_chat(network: str) -> None:
    """Regression for issue #24: get_chats was undecodable by clients once a chat
    existed, because llama_cpp.did declared the field as `timestamp_ns` while the
    canister sends `timestamp`. Candid field names are hashed, so they never
    matched and the candid decode failed with 'Failed to deserialize idl blob'.

    This test saves a chat (chats_resume -> new_chat -> run_update) and then calls
    get_chats. call_canister_api decodes the response with the deployed .did, so a
    field-name mismatch makes this fail. It also asserts the field is named
    `timestamp` (a YYYY-MM-DD_HH-MM-SS string, not nanoseconds), not `timestamp_ns`.
    """
    # Turn on chat saving and create one chat with content.
    call_canister_api(
        icp_yaml_path=ICP_YAML_PATH,
        canister_name=CANISTER_NAME,
        canister_method="chats_resume",
        canister_argument='()',
        network=network,
    )
    call_canister_api(
        icp_yaml_path=ICP_YAML_PATH,
        canister_name=CANISTER_NAME,
        canister_method="new_chat",
        canister_argument='(record { args = vec {"--prompt-cache"; "prompt.cache"} })',
        network=network,
    )
    call_canister_api(
        icp_yaml_path=ICP_YAML_PATH,
        canister_name=CANISTER_NAME,
        canister_method="run_update",
        canister_argument='(record { args = vec {"--prompt-cache"; "prompt.cache"; "--prompt-cache-all"; "-p"; "Joe loves"; "-n"; "1"} })',
        network=network,
    )

    response = call_canister_api(
        icp_yaml_path=ICP_YAML_PATH,
        canister_name=CANISTER_NAME,
        canister_method="get_chats",
        canister_argument='()',
        network=network,
    )
    if PRINT_RESPONSE:
        print(f"{current_func_name()}: response: {response}")
    # Must decode (the client uses the .did) and carry the correctly-named field.
    assert 'Ok' in response, response
    assert 'timestamp =' in response, response
    assert 'timestamp_ns' not in response, response

def test__remove_prompt_cache_1(network: str) -> None:
    response = call_canister_api(
        icp_yaml_path=ICP_YAML_PATH,
        canister_name=CANISTER_NAME,
        canister_method="remove_prompt_cache",
        canister_argument='(record { args = vec {"--prompt-cache"; "prompt.cache"} })',
        network=network,
    )
    if PRINT_RESPONSE:
        print(f"{current_func_name()}: response: {response}")
    assert "(variant { Ok" in response

def test__copy_prompt_cache_restore(network: str) -> None:
    response = call_canister_api(
        icp_yaml_path=ICP_YAML_PATH,
        canister_name=CANISTER_NAME,
        canister_method="copy_prompt_cache",
        canister_argument='(record { from = "prompt-save.cache"; to = "prompt.cache"} )',
        network=network,
    )
    if PRINT_RESPONSE:
        print(f"{current_func_name()}: response: {response}")
    assert "(variant { Ok" in response

def test__chats_pause(network: str) -> None:
    response = call_canister_api(
        icp_yaml_path=ICP_YAML_PATH,
        canister_name=CANISTER_NAME,
        canister_method="chats_pause",
        canister_argument='()',
        network=network,
    )
    if PRINT_RESPONSE:
        print(f"{current_func_name()}: response: {response}")
    expected_response = '(variant { Ok = record { status_code = 200 : nat16;} })'
    assert response == norm(expected_response)

def test__get_chats_err(network: str) -> None:
    response = call_canister_api(
        icp_yaml_path=ICP_YAML_PATH,
        canister_name=CANISTER_NAME,
        canister_method="get_chats",
        canister_argument='()',
        network=network,
    )
    if PRINT_RESPONSE:
        print(f"{current_func_name()}: response: {response}")
    assert 'Err' in response

def test__new_chat_2(network: str) -> None:
    response = call_canister_api(
        icp_yaml_path=ICP_YAML_PATH,
        canister_name=CANISTER_NAME,
        canister_method="new_chat",
        canister_argument='(record { args = vec {"--prompt-cache"; "prompt.cache"} })',
        network=network,
    )
    if PRINT_RESPONSE:
        print(f"{current_func_name()}: response: {response}")
    assert "(variant { Ok" in response

def test__run_update_2_2(network: str) -> None:
    response = call_canister_api(
        icp_yaml_path=ICP_YAML_PATH,
        canister_name=CANISTER_NAME,
        canister_method="run_update",
        canister_argument='(record { args = vec {"--prompt-cache"; "prompt.cache"; "--prompt-cache-all"; "--samplers"; "temperature"; "--temp"; "0.0"; "-n"; "3"; "-p"; "Joe loves writing stories"} })',
        network=network,
    )
    if PRINT_RESPONSE:
        print(f"{current_func_name()}: response: {response}")
    expected_response = '(variant { Ok = record { output = ""; conversation = " Joe loves wr"; error = ""; status_code = 200 : nat16; prompt_remaining = "iting stories"; generated_eog = false;} })'
    assert strip_token_accounting(response) == norm(expected_response)

def test__run_update_2_3(network: str) -> None:
    response = call_canister_api(
        icp_yaml_path=ICP_YAML_PATH,
        canister_name=CANISTER_NAME,
        canister_method="run_update",
        canister_argument='(record { args = vec {"--prompt-cache"; "prompt.cache"; "--prompt-cache-all"; "--samplers"; "temperature"; "--temp"; "0.0"; "-n"; "3"; "-p"; "Joe loves writing stories"} })',
        network=network,
    )
    if PRINT_RESPONSE:
        print(f"{current_func_name()}: response: {response}")
    expected_response = '(variant { Ok = record { output = ""; conversation = " Joe loves writing stori"; error = ""; status_code = 200 : nat16; prompt_remaining = "es"; generated_eog = false;} })'
    assert strip_token_accounting(response) == norm(expected_response)

def test__run_update_2_4(network: str) -> None:
    response = call_canister_api(
        icp_yaml_path=ICP_YAML_PATH,
        canister_name=CANISTER_NAME,
        canister_method="run_update",
        canister_argument='(record { args = vec {"--prompt-cache"; "prompt.cache"; "--prompt-cache-all"; "--samplers"; "temperature"; "--temp"; "0.0"; "-n"; "3"; "-p"; "Joe loves writing stories"} })',
        network=network,
    )
    if PRINT_RESPONSE:
        print(f"{current_func_name()}: response: {response}")
    expected_response = '(variant { Ok = record { output = ". He li"; conversation = " Joe loves writing stories. He li"; error = ""; status_code = 200 : nat16; prompt_remaining = ""; generated_eog = false;} })'
    assert strip_token_accounting(response) == norm(expected_response)

def test__run_update_2_5(network: str) -> None:
    response = call_canister_api(
        icp_yaml_path=ICP_YAML_PATH,
        canister_name=CANISTER_NAME,
        canister_method="run_update",
        canister_argument='(record { args = vec {"--prompt-cache"; "prompt.cache"; "--prompt-cache-all"; "--samplers"; "temperature"; "--temp"; "0.0"; "-n"; "3"; "-p"; ""} })',
        network=network,
    )
    if PRINT_RESPONSE:
        print(f"{current_func_name()}: response: {response}")
    expected_response = '(variant { Ok = record { output = "ked to play"; conversation = " Joe loves writing stories. He liked to play"; error = ""; status_code = 200 : nat16; prompt_remaining = ""; generated_eog = false;} })'
    assert strip_token_accounting(response) == norm(expected_response)

def test__remove_prompt_cache_cleanup(network: str) -> None:
    response = call_canister_api(
        icp_yaml_path=ICP_YAML_PATH,
        canister_name=CANISTER_NAME,
        canister_method="remove_prompt_cache",
        canister_argument='(record { args = vec {"--prompt-cache"; "prompt.cache"} })',
        network=network,
    )
    assert "(variant { Ok" in response

    response = call_canister_api(
        icp_yaml_path=ICP_YAML_PATH,
        canister_name=CANISTER_NAME,
        canister_method="remove_prompt_cache",
        canister_argument='(record { args = vec {"--prompt-cache"; "prompt-save.cache"} })',
        network=network,
    )
    assert "(variant { Ok" in response

# -----------
def test__run_query_err(identity_anonymous: Dict[str, str], network: str) -> None:
    # double check the identity_anonymous fixture worked
    assert identity_anonymous["identity"] == "anonymous"
    assert identity_anonymous["principal"] == "2vxsx-fae"

    response = call_canister_api(
        icp_yaml_path=ICP_YAML_PATH,
        canister_name=CANISTER_NAME,
        canister_method="run_query",
        canister_argument='(record { args = vec {"--prompt"; "Patrick loves ice-cream. On a hot day "; "--n-predict"; "20"; "--ctx-size"; "128"} })',
        network=network,
    )
    assert "(variant { Err" in response

def test__run_query(network: str) -> None:
    response = call_canister_api(
        icp_yaml_path=ICP_YAML_PATH,
        canister_name=CANISTER_NAME,
        canister_method="run_query",
        canister_argument='(record { args = vec {"--prompt"; "Patrick loves ice-cream. On a hot day "; "--n-predict"; "20"; "--ctx-size"; "128"} })',
        network=network,
    )
    assert "(variant { Ok" in response

# Sampling arguments that common_sampler_init throws on. In the canister a throw
# traps (a local replica rejects Wasm exceptions, README-0005), so it checks them
# first and returns an Err with upstream's message. Only the wasm can show this:
# natively the throw would be caught.
GRAMMAR_ERRORS = [
    (["--grammar", 'root ::= root \\"a\\"'], "failed to parse grammar"),
    (
        ["--grammar", 'root ::= \\"a\\"', "-l", "2-inf"],
        "EOG tokens cannot be banned when a grammar is set",
    ),
    (
        ["--grammar", "%llguidance {}"],
        "failed to parse grammar: llguidance is not enabled",
    ),
    (
        ["-j", '{\\"type\\":\\"string\\"}', "-l", "2-inf"],
        "EOG tokens cannot be banned when a grammar is set",
    ),
]


def run_update_with(network: str, extra_args: list, new_chat: bool = True) -> str:
    if new_chat:
        call_canister_api(
            icp_yaml_path=ICP_YAML_PATH,
            canister_name=CANISTER_NAME,
            canister_method="new_chat",
            canister_argument='(record { args = vec {"--prompt-cache"; "grammar.cache"} })',
            network=network,
        )
    args = ["--prompt-cache", "grammar.cache", *extra_args, "-p", "Hi", "-n", "8"]
    candid_args = "; ".join(f'"{a}"' for a in args)
    return call_canister_api(
        icp_yaml_path=ICP_YAML_PATH,
        canister_name=CANISTER_NAME,
        canister_method="run_update",
        canister_argument=f"(record {{ args = vec {{{candid_args}}} }})",
        network=network,
    )


@pytest.mark.parametrize("extra_args, message", GRAMMAR_ERRORS)
def test__sampling_args_err(network: str, extra_args: list, message: str) -> None:
    response = run_update_with(network, extra_args)
    assert "(variant { Err" in response, response
    assert f'error = "{message}"' in response, response


def test__valid_grammar(network: str) -> None:
    response = run_update_with(
        network, ["--grammar", 'root ::= \\"Once upon a time\\"', "--temp", "0"]
    )
    assert "(variant { Ok" in response, response
    # max_tokens of this suite stops the call early: a non-empty prefix of the
    # grammar's string shows that the grammar was applied.
    output = re.search(r'output = "([^"]*)"', response).group(1)
    assert output and "Once upon a time".startswith(output), response


@pytest.mark.parametrize(
    "extra_args",
    [
        ["-l", "2-inf"],  # an EOG ban without a grammar
        ["-j", '{\\"type\\":\\"string\\"}', "--temp", "0"],  # a JSON schema
    ],
)
def test__sampling_args_ok(network: str, extra_args: list) -> None:
    response = run_update_with(network, extra_args)
    assert "(variant { Ok" in response, response


def test__run_update_after_sampling_args_err(network: str) -> None:
    response = run_update_with(network, ["--grammar", 'root ::= root \\"a\\"'])
    assert "(variant { Err" in response, response
    # the same chat goes on: the Err left nothing behind
    response = run_update_with(network, [], new_chat=False)
    assert "(variant { Ok" in response, response


def test__sampling_args_err_with_model(network: str) -> None:
    # --model in the same call: this call loads the model, and the load must not
    # trap on the grammar either. The model stays loaded afterwards.
    response = run_update_with(
        network, ["--model", "models/tiny.gguf", "--grammar", 'root ::= root \\"a\\"']
    )
    assert "(variant { Err" in response, response
    assert 'error = "failed to parse grammar"' in response, response
    response = run_update_with(network, [])
    assert "(variant { Ok" in response, response


def test__malformed_grammar_still_traps(network: str) -> None:
    # The grammar parser itself throws, so the canister cannot check first:
    # the call traps with upstream's message (README-contributors-guide.md, bug
    # class 1). An Err here means the limitation is gone: update the docs.
    response = run_update_with(network, ["--grammar", 'root ::= \\"a'])
    assert "UNCAUGHT C++ EXCEPTION" in response, response
    assert "unexpected end of input" in response, response


def test__remove_grammar_cache(network: str) -> None:
    response = call_canister_api(
        icp_yaml_path=ICP_YAML_PATH,
        canister_name=CANISTER_NAME,
        canister_method="remove_prompt_cache",
        canister_argument='(record { args = vec {"--prompt-cache"; "grammar.cache"} })',
        network=network,
    )
    assert "(variant { Ok" in response


def test__remove_prompt_cache(network: str) -> None:
    response = call_canister_api(
        icp_yaml_path=ICP_YAML_PATH,
        canister_name=CANISTER_NAME,
        canister_method="remove_prompt_cache",
        canister_argument='(record { args = vec {"--prompt-cache"; "prompt.cache"} })',
        network=network,
    )
    assert "(variant { Ok" in response

def test__remove_log_file(network: str) -> None:
    response = call_canister_api(
        icp_yaml_path=ICP_YAML_PATH,
        canister_name=CANISTER_NAME,
        canister_method="remove_log_file",
        canister_argument='(record { args = vec {"--log-file"; "main.log"} })',
        network=network,
    )
    assert "(variant { Ok" in response

def test__log_resume(network: str) -> None:
    response = call_canister_api(
        icp_yaml_path=ICP_YAML_PATH,
        canister_name=CANISTER_NAME,
        canister_method="log_resume",
        canister_argument='()',
        network=network,
    )
    expected_response = '(variant { Ok = record { status_code = 200 : nat16;} })'
    assert response == norm(expected_response)
