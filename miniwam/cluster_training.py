import os
"""Compile numerical kernels and warm backward before the first training update."""
import json
import time
from contextlib import nullcontext

import torch

from .prism_cache import PRISM_KEYS


def accumulation_context(model, *, distributed, fsdp, forward_step, accumulation):
    if distributed and not fsdp and accumulation > 1 and (forward_step + 1) % accumulation:
        return model.no_sync()
    return nullcontext()


def batch_to_device(batch, device, dtype):
    keys = ('actions', 'text_mask', 'proprio', 'action_is_pad', 'main_present',
            'wrist_present', 'z_t_main', 'z_fwd_main', 'z_t_wrist', 'z_fwd_wrist',
            'text_embeds', 'z_rgb_main', 'z_rgb_wrist', 'token_score_main', 'token_score_wrist',
            'z_rgb_fwd_main', 'z_rgb_fwd_wrist', 'z_mem_main', 'memory_age', 'z_mem_edge_main', *PRISM_KEYS)
    return {key: value.to(device=device, dtype=dtype if value.is_floating_point() else value.dtype,
                          non_blocking=True)
            for key, value in batch.items() if key in keys}


def get_rng_state():
    return {'cpu': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state()}


def set_rng_state(state):
    torch.set_rng_state(state['cpu'].cpu())
    torch.cuda.set_rng_state(state['cuda'].cpu())


def restore_rank_rng(states, *, rank, seed, global_step):
    """Retain existing streams; seed additional ranks independently on expansion."""
    if rank < len(states):
        set_rng_state(states[rank])
        return 'checkpoint'
    # A new rank has no saved stream. Never clone another rank's noise stream.
    expanded_seed = (int(seed) + 1000003 * (int(global_step) + 1) + int(rank)) % (2**63 - 1)
    torch.manual_seed(expanded_seed)
    return f'new_rank_seed:{expanded_seed}'


def compile_kernels(model, backend='inductor'):
    # Compile bound methods: no wrapper modules and no checkpoint key renaming.
    # Sampling, logging, Python counters and optimizer updates remain outside the graphs.
    options = dict(backend=backend, fullgraph=False, dynamic=False)
    torch._dynamo.config.suppress_errors = False
    model.mot.forward = torch.compile(model.mot.forward, **options)
    model.context_encoder.encode_context = torch.compile(model.context_encoder.encode_context, **options)
    if getattr(model, 'stage', None) == 1:
        for encoder in (model.latent_encoder, model.wrist_latent_encoder):
            encoder.posterior_parameters = torch.compile(encoder.posterior_parameters, **options)
        for decoder in (model.reconstruction_decoder, model.wrist_reconstruction_decoder):
            if decoder is not None:
                decoder.forward = torch.compile(decoder.forward, **options)


def validate_compiled_gradients(model, eager_grads, tolerance=0.08):
    """Allow AOT's exact-zero materialization, preserving eager optimizer semantics."""
    diff_sq = norm_sq = 0.0
    materialized = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        expected = eager_grads.get(name)
        actual = parameter.grad
        if expected is None:
            if actual is not None:
                if torch.count_nonzero(actual).item():
                    raise RuntimeError(f'Compiled nonzero gradient for eager-unused parameter: {name}')
                materialized.append((name, parameter))
            continue
        if actual is None:
            raise RuntimeError(f'Compiled gradient missing for eager-used parameter: {name}')
        actual = actual.detach().cpu()
        if not torch.isfinite(actual).all():
            raise RuntimeError(f'Non-finite compiled gradient: {name}')
        diff_sq += float((actual.float() - expected.float()).square().sum())
        norm_sq += float(expected.float().square().sum())
    relative_error = (diff_sq / max(norm_sq, 1e-30)) ** 0.5
    if relative_error > tolerance:
        raise RuntimeError(f'Compiled gradient relative L2 error {relative_error} > {tolerance}')
    model._compiled_materialized_unused_grads = materialized
    return relative_error, [name for name, _ in materialized]


def clear_materialized_unused_grads(model):
    """Do not create Adam moments or apply decay to eager-unused parameters."""
    for name, parameter in getattr(model, '_compiled_materialized_unused_grads', ()):
        if parameter.grad is not None:
            if torch.count_nonzero(parameter.grad).item():
                raise RuntimeError(f'Previously eager-unused parameter acquired a nonzero gradient: {name}')
            parameter.grad = None


def warm_compile(model, batch, *, dtype, output_dir, rank, backend='inductor'):
    """Compare eager/compiled gradients without applying any optimizer update."""
    rng = get_rng_state()
    step = model._global_step
    model.train()

    def run():
        model.zero_grad(set_to_none=True)
        set_rng_state(rng)
        model._global_step = step
        torch.cuda.synchronize()
        started_run = time.monotonic()
        with torch.autocast('cuda', dtype=dtype, enabled=dtype != torch.float32):
            loss, _ = model(**batch)
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite loss during compilation warmup.')
        loss.backward()
        torch.cuda.synchronize()
        return float(loss.detach()), time.monotonic() - started_run

    started = time.monotonic()
    run()  # Warm eager CUDA kernels before collecting the reference timing.
    eager_loss, eager_seconds = run()
    eager_grads = {name: p.grad.detach().cpu().clone() for name, p in model.named_parameters()
                   if p.requires_grad and p.grad is not None}
    compile_kernels(model, backend)
    compiled_loss, _ = run()
    torch.testing.assert_close(torch.tensor(compiled_loss), torch.tensor(eager_loss), rtol=0.03, atol=0.001)
    # 0.08 suits a fresh model. Late in training the bf16 gradients are small and noisy and the same check gives
    # 0.05-0.16 on a resume (rt_tome50_f4 failed its restart at step 11146 with 0.11 / 0.16 on two ranks, 2026-12-02),
    # so a resumed model gets 0.3 (a wrong graph gives an error of order 1). MINIWAM_COMPILE_GRAD_TOL overrides both.
    tolerance = float(os.environ.get('MINIWAM_COMPILE_GRAD_TOL', 0.08 if step == 0 else 0.3))
    relative_error, materialized_names = validate_compiled_gradients(model, eager_grads, tolerance)
    del eager_grads
    # Warm a second backward and require a stable cached graph before formal updates.
    _, compiled_seconds = run()
    clear_materialized_unused_grads(model)
    report = dict(rank=rank, backend=backend, eager_loss=eager_loss, compiled_loss=compiled_loss,
                  gradient_relative_l2_error=relative_error, seconds=time.monotonic() - started,
                  max_memory_gib=torch.cuda.max_memory_allocated() / 2**30,
                  eager_forward_backward_seconds=eager_seconds,
                  compiled_forward_backward_seconds=compiled_seconds,
                  forward_backward_speedup=eager_seconds / compiled_seconds,
                  eager_unused_zero_gradients_restored=materialized_names,
                  optimizer_updates=0, rng_restored=True)
    from torch._dynamo.utils import counters
    report['compiled_unique_graphs'] = counters['stats']['unique_graphs']
    if report['compiled_unique_graphs'] == 0:
        raise RuntimeError('No compiled graphs were produced during warmup.')
    (output_dir / f'compile_validation_rank{rank}.json').write_text(json.dumps(report, indent=2) + '\n')
    model.zero_grad(set_to_none=True)
    model._global_step = step
    set_rng_state(rng)
    torch.cuda.reset_peak_memory_stats()
    return report
