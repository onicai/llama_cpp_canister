# Security policy

## Reporting a vulnerability

Report it privately: on this repository's
[Security page](https://github.com/onicai/llama_cpp_canister/security), click
"Report a vulnerability". Please do not open a public issue or pull request
for it.

Describe the affected version, how to reproduce it, and what an attacker gains.
You are credited in the published advisory, unless you prefer not to be.

## Supported versions

Fixes go into the next release, on top of the latest one. Older releases get no
fixes. To get a fix, upgrade your canister to the fixed release.

## What counts

- A flaw in the canister or in the scripts of a release that lets someone do what
  they should not, such as a caller without access who can use the model, read
  another caller's data or stop the canister.
- Not something only the canister's own controller can do: a controller already
  has full access to the canister and its files.
- For a flaw in llama.cpp itself, report to
  [llama.cpp](https://github.com/ggml-org/llama.cpp/security). When in doubt, or
  when it is in our changes to llama.cpp, report it here.

Confirmed vulnerabilities in a released version are published as
[security advisories](https://github.com/onicai/llama_cpp_canister/security/advisories), with a
CVE.
