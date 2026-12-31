# DGL architecture

A DGL program describes a workflow in terms of model and tensor operations.
The CLI can run a handwritten script. The generation C API renders a script
from request parameters and binds input tensors to its entry point. Both paths
use the same compiler and executor. The C API keeps the rendered source in
`generation_info`. See the [language guide](../dgl.md) and
[C API internals](c_api.md).

## From source to execution

1. **Compile the script.** The compiler parses the source, resolves calls and
   arguments against the built-in registry or user functions, and checks their
   types. It records which values each statement needs and when operations
   use model weights. For a configuration-dependent `if`, it checks both
   branches and records resource uses from the selected branch. This is enough
   for `--check` to validate a program without loading model weights.
2. **Plan the run.** With auto-fit enabled, the runtime combines the graph's
   weight-use phases with model parameter sizes, weights already resident in
   the context, and current RAM and device budgets. It chooses where to keep
   weights and respects explicit backend and split settings. Models first
   encountered inside an iteration join the plan when their loader executes.
   When a component can move to another discrete GPU with a positive budget,
   the plan first executes the graph once as a dry run (`sd::DryRun`).
   Each `GGMLRunner::compute()` builds and measures its graph, tracks the
   weights it reads and returns zeros without allocating compute buffers.
   The measurement includes live runner caches and newly staged outputs.
   Only successful calls publish cache shapes, which expire at runner end.
   The conditioning cache is bypassed. GPU VAE tiling measures one spatial tile
   with all its temporal chunks and the rolling window, without allocating
   device buffers or launching tile kernels. It retries on the host if needed.
   A layout that does not fit reports an allocation failure when the caller
   supports a smaller retry or enters an `sd::DryRun::Fallback` scope.
   Without a fallback, an over-budget graph still contributes its estimate.
   If neither the whole graph nor its segments can be measured, the dry run
   fails. Measurement checks host memory without reclaiming it. Layer splits
   charge weights to their planned backends without moving resident copies.
   The executor runs an operation's `dry_run` hook when present. Saves skip
   file writes. Media encoders still produce bytes for downstream decoders.
   Events stay quiet
   and logs drop to debug level. An incomplete automatic dry run keeps the
   full weight size and at least the default compute reserve for each model.
   An explicit `--dry-run` always measures the graph, including when auto-fit
   is disabled. It propagates errors to the caller and returns a void DGL
   result after planning. It skips the normal execution step.
3. **Execute the graph.** The executor evaluates the bound calls in source
   order and releases intermediate values after their last use. As execution
   advances, the model manager uses the plan's next-use information to reclaim
   idle weight buffers under memory pressure. The value returned by `main`
   becomes the program result.

With automatic downloads enabled, the CLI and server validate the script and
prepare its model files before execution. The
[DGL model-source adapter](../../examples/common/dgl_model_sources.cpp) parses
the annotations and applies the destination and host policies. It submits the
authorized targets to the [shared downloader](../../examples/common/download.h),
which handles HTTPS, retries, checkpoints, integrity checks, and progress.
The server also uses the adapter without automatic downloads. It reports the
state of each declared file without network access and downloads the selected
files in separate jobs on a dedicated worker, so a download never holds the
generation context.

## Built-ins, operations and models

The registry describes a built-in's script name, parameters, defaults and
return type. The compiler uses that contract to check calls. At execution,
the binding converts script values to typed C++ arguments, calls an operation
or model loader, and wraps its result for the script. The same registry supplies
the [built-in function catalog](../dgl-builtins.md).

Operations implement work such as sampling, tensor slicing and media decoding.
They take concrete tensors, model objects, options and event interfaces. Models
own their runners, weight registrations and model-specific inference. Operations
can call models. Both use shared tensor, backend and runtime primitives. Script
values, syntax, registry entries and executor state stay on the language side
of the binding. Model code is independent of operations and bindings.

For example, a sampling run can use a classifier-free guidance (CFG) predictor.

```dgl
pos = predictor(model, positive)
guided = cfg(pos, predictor(model, negative), scale = 7)
latent = sample(start, sigmas, predict = guided, rng = rng)
```

The first two statements describe which model and conditions to evaluate and how
to combine the predictions. They keep the model reachable. The sampling
operation drives the solver and evaluates that predictor at each required
step. The resource plan therefore accounts for diffusion weights during
`sample`. Each sampling call owns its prediction history and reports sampling
events through the run's shared progress dispatcher.

For built-ins registered with duration logging, the executor logs one INFO
message per successful call. Durations below one second use milliseconds and
durations of one second or more use seconds. Both use two decimal places, as in
`vae_encode completed in 842.30 ms` and `sample completed in 6.41 s`.
The duration covers the operation after argument evaluation, including any
on-demand weight preparation, preprocessing and postprocessing within the
call. A cache hit reports the time spent serving that invocation.

By default, the executor logs the total elapsed time at INFO level after each
successful graph execution, for example `DGL execution completed in 9.58 s`. This
includes pruning expired resources, creating and releasing the run plan, and
all work performed by the script. Compilation, host input binding and C API
result conversion fall outside the timed interval. The `log_execution_time`
context option controls this message independently of built-in timings.

## What the context retains

A context owns backend settings, memory budgets and the model cache. A
persistent context can reuse a loaded component across scripts when its
normalized loader settings and source dependencies still match. A run-once
context can release it after its last use. Releasing a script binding and
evicting cached weights are therefore separate lifetime decisions.

One context runs one program at a time. Each run gets a fresh placement plan
and its own progress and cancellation state. The active sampling pass sends
its selected previews with the completed step event. Two runs of the same
source can choose different weight placement as cached resources or available
memory change. See [context execution settings](../dgl.md#context-execution-settings).
