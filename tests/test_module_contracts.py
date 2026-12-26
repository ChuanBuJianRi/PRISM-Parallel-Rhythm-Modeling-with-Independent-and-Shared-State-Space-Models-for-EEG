from copy import deepcopy

import pytest
import torch

from Utils.config import get_config
from Models import PRISMEEGEncoder
from Models.hpd import HPDTracker
from Models.ssm import BandSSMEncoder, CTSSMState, DiagonalCTSSM
from Models.wavelet import LearnableLiftingWavelet
from Pretrain.objectives.losses import (
    analytic_coefficient_loss, complex_latent_prediction_loss,
    local_band_energy_prediction_loss, view_consistency_loss,
)
from Utils import make_synthetic_batch


def test_float64_signal_matches_fp32_without_mutating_input():
    torch.manual_seed(20)
    model = PRISMEEGEncoder(get_config('debug').model).eval()
    batch = make_synthetic_batch(batch_size=1, channels=10, sampling_rate_hz=64, seconds=1)
    double_batch = deepcopy(batch)
    double_batch['signal'] = double_batch['signal'].double().requires_grad_()
    with torch.no_grad():
        expected = model(batch).pooled
    actual = model(double_batch).pooled
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    actual.square().mean().backward()
    assert double_batch['signal'].dtype == torch.float64
    assert torch.isfinite(double_batch['signal'].grad).all()
    batch['signal'] = batch['signal'].long()
    with pytest.raises(TypeError, match='floating-point'):
        model(batch)


@pytest.mark.parametrize('which', ['time_only', 'mode_only', 'both'])
def test_optional_loss_masks_match_explicit_full_masks(which):
    torch.manual_seed(21)
    prediction = torch.randn(2, 3, 4, 7, dtype=torch.complex64, requires_grad=True)
    target = torch.randn_like(prediction)
    modes = torch.tensor([[1., .5, 0.], [1., 1., .2]])
    times = torch.tensor([[True]*5+[False]*2, [False]+[True]*6])
    optional = dict(observability=None if which == 'time_only' else modes,
                    time_mask=None if which == 'mode_only' else times)
    explicit = dict(observability=torch.ones_like(modes) if which == 'time_only' else modes,
                    time_mask=torch.ones_like(times) if which == 'mode_only' else times)
    functions = [
        lambda **kw: complex_latent_prediction_loss(prediction, target, normalization_scope='band', **kw),
        lambda **kw: local_band_energy_prediction_loss(prediction, target[:, :, 0], window_steps=3, **kw),
        lambda **kw: analytic_coefficient_loss(prediction[:, :, 0], target[:, :, 0], **kw)[0],
        lambda observability, time_mask: view_consistency_loss(prediction, target, shared_observability=observability, time_mask=time_mask)[0],
    ]
    for fn in functions:
        actual, expected = fn(**optional), fn(**explicit)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        a = torch.autograd.grad(actual, prediction, retain_graph=True)[0]
        b = torch.autograd.grad(expected, prediction, retain_graph=True)[0]
        torch.testing.assert_close(a, b, atol=0, rtol=0)


@pytest.mark.parametrize('length', [16, 17, 65])
def test_wavelet_reconstruction_after_kernel_perturbation(length):
    torch.manual_seed(22)
    wavelet = LearnableLiftingWavelet(4, 5, 200.)
    with torch.no_grad():
        for p in wavelet.parameters():
            p.add_(torch.randn_like(p) * .1)
    signal = torch.randn(2, 3, length, requires_grad=True)
    reconstructed = wavelet.reconstruct(wavelet.decompose(signal, torch.tensor([64., 200.])))
    torch.testing.assert_close(reconstructed, signal, atol=1e-6, rtol=1e-5)
    gradient = torch.autograd.grad(reconstructed.sum(), signal)[0]
    torch.testing.assert_close(gradient, torch.ones_like(signal), atol=1e-6, rtol=1e-5)


def test_spatial_reference_and_channel_order_invariance():
    torch.manual_seed(23)
    model = PRISMEEGEncoder(get_config('debug').model).eval()
    batch = make_synthetic_batch(batch_size=1, channels=10, sampling_rate_hz=64, seconds=1)
    referenced = deepcopy(batch)
    referenced['signal'] += torch.randn(1, 1, 64) * 3
    permutation = torch.randperm(10)
    permuted = deepcopy(batch)
    for key in ('signal', 'channel_positions', 'channel_mask', 'position_mask', 'observation_mask'):
        permuted[key] = permuted[key][:, permutation]
    with torch.no_grad():
        expected = model(batch)
        for other in (referenced, permuted):
            result = model(other)
            # FP32 spatial solves differ slightly under reordered summation;
            # normalization amplifies tiny errors in weakly observed modes.
            for actual, reference in zip(result.scalp_bands, expected.scalp_bands):
                assert (actual - reference).norm() / reference.norm() < 1e-5
            for actual, reference in zip(result.fast_latents, expected.fast_latents):
                assert (actual - reference).norm() / reference.norm() < 3e-4


def test_ssm_parallel_and_recurrent_values_states_and_gradients():
    torch.manual_seed(24)
    module = DiagonalCTSSM(3, 4, .001, 100.)
    x = torch.randn(2, 2, 3, 17, dtype=torch.complex64, requires_grad=True)
    initial = CTSSMState(torch.randn(2, 2, 3, 4, dtype=torch.complex64))
    dt = torch.tensor([.01, .02])
    parallel, final = module(x, dt, initial)
    state, values = initial, []
    for i in range(x.shape[-1]):
        y, state = module.step(x[..., i], dt, state)
        values.append(y)
    recurrent = torch.stack(values, -1)
    torch.testing.assert_close(parallel, recurrent, atol=5e-6, rtol=1e-4)
    torch.testing.assert_close(final.value, state.value, atol=5e-6, rtol=1e-4)
    parameters = (x, *module.parameters())
    a = torch.autograd.grad(parallel.abs().square().mean() + final.value.abs().square().mean(), parameters)
    b = torch.autograd.grad(recurrent.abs().square().mean() + state.value.abs().square().mean(), parameters)
    for first, second in zip(a, b):
        torch.testing.assert_close(first, second, atol=1e-5, rtol=1e-3)


def test_ssm_checkpoint_recomputation_preserves_dropout_and_gradients():
    torch.manual_seed(25)
    regular = BandSSMEncoder(8, 8, 4, 3, 2, .2, .001, 100., .5)
    checkpointed = deepcopy(regular)
    checkpointed.gradient_checkpointing = True
    x = torch.randn(1, 8, 17, dtype=torch.complex64)
    outputs, grads = [], []
    for model in (regular, checkpointed):
        torch.manual_seed(26)
        y, _, state = model(x, .01)
        loss = y.abs().square().mean() + sum(s.value.abs().square().mean() for s in state.layers)
        loss.backward()
        outputs.append(y)
        grads.append([p.grad for p in model.parameters()])
    torch.testing.assert_close(outputs[0], outputs[1], atol=0, rtol=0)
    for a, b in zip(*grads):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_hpd_block_updates_match_sample_by_sample_covariance():
    torch.manual_seed(27)
    tracker = HPDTracker(4, 4., 2., 1e-4, .05)
    signal = torch.randn(2, 4, 35, dtype=torch.complex64)
    valid = torch.rand(2, 35) > .3
    result = tracker(signal, dt=1/64, validity=valid)
    eye = torch.eye(4, dtype=torch.complex64).expand(2, -1, -1)
    covariance = eye.clone()
    alpha = torch.exp(torch.tensor(-1/128))
    expected = []
    for i in range(35):
        x = signal[..., i]
        outer = x.unsqueeze(-1) * x.conj().unsqueeze(-2)
        power = outer.diagonal(dim1=-2, dim2=-1).real.mean(-1)
        target = .95 * outer + .05 * power[:, None, None] * eye + 1e-4 * eye
        covariance = alpha * covariance + (1-alpha) * valid[:, i, None, None] * target
        if i in result.sample_indices.tolist():
            expected.append(covariance)
    torch.testing.assert_close(result.covariance, torch.stack(expected, 1), atol=2e-6, rtol=1e-5)
    assert torch.linalg.eigvalsh(result.covariance).min() > 0
