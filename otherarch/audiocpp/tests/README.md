# Audio.cpp ACE-Step 1.5 checks

Start KoboldCpp with a standalone Audio.cpp ACE-Step 1.5 GGUF as
`--musicllm`. Run `python otherarch/audiocpp/tests/ace_step.py` and use
`--port` if needed. The test checks direct diffusion, metadata planning,
5 Hz code generation and reuse, and a cover of the original test clip.
Repeat with `--musiclowvram` to exercise staged model loading.

# ACE Music checks

With a local KoboldCpp server running an ACE Music V1 Flash GGUF on port
5001, run `python otherarch/audiocpp/tests/ace_music.py`. Use `--port` to
select another local port. This submits a four-second song request with lyrics,
checks the plan's code range and length, renders stereo PCM and reuses the
same plan for mono MP3.

## Offline graph compatibility probe

The standalone test uses the vendored Audio.cpp backend and KoboldCpp GGML.
The compatibility header is included by the ACE Music build and lives outside the sync tree.
It covers the single-backend calls used by ACE Music at Audio.cpp d5d3981d.
The offline model uses independent graphs with persistent state. Scheduler
regions, graph slicing, and a separate MoE runtime are unnecessary for this
test. Graphs share scratch storage and must execute serially. Consume each
output before writing the next input.

From the repository root, with w64devkit on PATH and the Windows default
backend built, run the following PowerShell commands.

```powershell
$audio = 'otherarch/audiocpp'
$core = "$audio/upstream/src/framework/core"
$env:Path = (Get-Location).Path + ';' + $env:Path
$probe = "$env:TEMP/kcpp-graph-test.exe"
g++.exe -std=c++17 -O1 -Wall -Wextra "-I$audio/compat" "-I$audio/upstream/include" -Iggml/include `
    "$audio/tests/prepared_graph.cpp" "$core/backend.cpp" "$core/execution_context.cpp" `
    "$core/module.cpp" koboldcpp_default.dll.a -o $probe
if ($LASTEXITCODE -eq 0) { & $probe }
```

For Vulkan, link against `koboldcpp_vulkan.dll` instead of
`koboldcpp_default.dll.a`, then run `& $probe vulkan 0` with the desired
device index. Tests cover shared prefill and step buffers, persistent views,
zeroing, repeated release and reallocation, external weights, and a single
non-releasable graph.

To check the call surface against a separate upstream checkout, set
`$sourceRoot` to its root and run the loop below. This checks syntax only.
The precision alias is local to the probe. The model still needs compatible
implementations of its other framework dependencies before it can link.

```powershell
foreach ($file in Get-ChildItem "$sourceRoot/src/models/ace_music/*.cpp") {
    g++.exe -std=c++17 -fsyntax-only "-I$audio/compat" "-I$sourceRoot/include" `
        -Iggml/include -DGGML_PREC_DEFAULT=GGML_PREC_UNDEFINED $file.FullName
    if ($LASTEXITCODE -ne 0) { throw $file.Name }
}
```
