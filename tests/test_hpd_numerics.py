import pytest
import torch

from Models.hpd import (
    _ClampedHermitianExp,
    hermitian_matrix_exp,
    make_hermitian,
    tangent_features_to_hpd,
)
from Pretrain.objectives.losses import hpd_airm_loss


@pytest.mark.parametrize("spectrum", [
    [0., 0., 0.], [-2., -2., 1.], [0., 1e-9, 2e-9],
])
def test_spectral_exp_repeated_and_close_eigenvalue_gradients(spectrum):
    generator = torch.Generator().manual_seed(42)
    q, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.complex128, generator=generator))
    matrix = ((q * torch.tensor(spectrum, dtype=torch.float64)) @ q.mH).requires_grad_()
    stable_exp = lambda x: _ClampedHermitianExp.apply(make_hermitian(x))
    assert torch.autograd.gradcheck(stable_exp, (matrix,), eps=1e-6, atol=1e-5, rtol=1e-4)
    expected = torch.matrix_exp(make_hermitian(matrix))
    actual = stable_exp(matrix)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-10)
    upstream = torch.randn(3, 3, dtype=torch.complex128, generator=generator)
    actual_grad = torch.autograd.grad(actual, matrix, upstream, retain_graph=True)[0]
    expected_grad = torch.autograd.grad(expected, matrix, upstream)[0]
    torch.testing.assert_close(actual_grad, expected_grad, atol=1e-10, rtol=1e-8)


def test_spectral_exp_preserves_original_forward_and_clipping():
    generator = torch.Generator().manual_seed(10)
    matrix = make_hermitian(torch.randn(2, 8, 8, dtype=torch.complex64, generator=generator))
    values, vectors = torch.linalg.eigh(matrix)
    expected = make_hermitian((vectors * values.clamp(-20, 20).exp().to(vectors.dtype).unsqueeze(-2)) @ vectors.mH)
    torch.testing.assert_close(hermitian_matrix_exp(matrix), expected, atol=0, rtol=0)
    # Repeated eigenvalues outside the clipping range have zero scalar
    # derivative. Cross-eigenspace derivatives must still remain finite.
    diagonal = torch.tensor([-25., -25., 0., 25., 25.], dtype=torch.float64, requires_grad=True)
    result = _ClampedHermitianExp.apply(torch.diag(diagonal).to(torch.complex128))
    torch.testing.assert_close(result.diagonal().real, diagonal.clamp(-20, 20).exp())
    result.real.sum().backward()
    torch.testing.assert_close(diagonal.grad, torch.tensor([0., 0., 1., 0., 0.], dtype=torch.float64))


def test_zero_hpd_prediction_has_finite_nonzero_training_gradient():
    features = torch.zeros(1, 1, 65, requires_grad=True)
    target = torch.diag(torch.arange(1., 9.)).to(torch.complex64)[None, None]
    loss = hpd_airm_loss(tangent_features_to_hpd(features, rank=8), target)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(features.grad).all()
    assert features.grad.abs().sum() > 0
    with torch.no_grad():
        improved = features - 0.001 * features.grad
        assert hpd_airm_loss(tangent_features_to_hpd(improved, rank=8), target) < loss
