# Codex kernel experiment prompt

Apply the campaign contract in [program.md](program.md). This prompt
covers kernel authoring inside one working `candidate.py`.

1. **Profile.** Identify the exact operation, dimensions, strides, dtypes,
   old temporary tensors and expected bytes saved. Inspect the running
   MLX and MLX-LM implementations. Estimate the maximum full-step benefit.
   The layer profile includes its MLP and backward pass. A Python trace
   alone cannot establish which native GPU kernel executed.
2. **Design.** Pick one change and state its prediction. Candidates include
   fusing a depthwise convolution with SiLU, removing a materialized
   transpose, or reducing DeltaNet backward intermediates. Consider
   threadgroup memory, register pressure and tail tiles. Do not change
   accumulation precision, use approximate attention, shorten the time
   axis or detach recurrent state.
3. **Implement.** Start with built-in differentiable MLX operations.
   When a custom kernel is justified, keep its source inline in the
   candidate. Use the installed MLX Metal API, cache the kernel object,
   and provide a correct differentiable path, including a VJP when
   required. Handle every head and all weight gradients. Bound every
   memory access. Preserve a correct fallback for unsupported shapes.
   Keep the same layer object and weights. No global monkey-patching.
4. **Falsify.** Check odd lengths around tile boundaries, zero and
   repeated values, random cotangents, extreme decay, causal suffix
   perturbations and noncontiguous inputs as applicable. Use disposable
   in-memory checks without modifying the campaign evaluator. Check
   both gradients and outputs against the unmodified operation. Report
   maximum errors, including any failure. Test long windows on the
   actual path before promotion.
5. **Measure.** Use the evaluator's fresh-process runs. Inspect `lines`
   from the first traced pass. If a candidate uses shape-specific paths,
   list the paths still missing coverage. A fallback-only profile is
   inconclusive. Keep diagnostic captures separate from timing. Never
   use the speed of a single kernel as the full training result.
