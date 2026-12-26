"""Reference calculations and spectral derivatives of the spatial readout."""
import pytest
import torch

from Models.covariance import spatial_log_covariance


def reference(latents, masks, basis):
    # Project every sample explicitly, as in the original offline ridge probe.
    rows, cols = torch.triu_indices(len(basis), len(basis))
    parts = []
    for z, mask in zip(latents, masks, strict=True):
        samples = z.masked_fill(~mask[:, None, None, :], 0).flatten(2)
        y = basis.to(z.dtype) @ samples
        cov = (y @ y.mH).real / (mask.sum(-1) * z.size(2))[:, None, None]
        scale = cov.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-8)
        values, vectors = torch.linalg.eigh((cov / scale[:, None, None]).double())
        logs = (0.9 * values.clamp_min(0) + 0.1).log()
        parts.append(((vectors * logs[:, None, :]) @ vectors.mT)[:, rows, cols])
    return torch.cat(parts, dim=1)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_equivalent_to_sensor_space_readout(dtype):
    gen = torch.Generator().manual_seed(413)
    basis = torch.randn(19, 8, dtype=torch.double, generator=gen)
    xs = [torch.randn(3, 8, d, n, generator=gen, dtype=dtype, requires_grad=True)
          for d, n in zip((2, 3, 2, 3, 4), (63, 31, 15, 7, 8))]
    masks = [torch.rand(3, x.size(-1), generator=gen) > .2 for x in xs]
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out = spatial_log_covariance(xs, masks, basis)
    assert out.shape == (3, 950) and out.dtype == xs[0].real.dtype
    tol = 2e-5 if dtype == torch.complex64 else 1e-11
    torch.testing.assert_close(out.double(), reference(xs, masks, basis), atol=tol, rtol=tol)
    out[0].sum().backward()
    for x, m in zip(xs, masks):
        assert x.grad.isfinite().all() and x.grad[0].abs().sum() > 0
        assert not x.grad[1:].count_nonzero()
        assert not x.grad.masked_select(~m[:, None, None, :]).count_nonzero()


@pytest.mark.parametrize("repeated", [True, False])
def test_derivative_at_repeated_or_rank_deficient_eigenvalues(repeated):
    gen = torch.Generator().manual_seed(216)
    if repeated:
        x = torch.eye(3, dtype=torch.cdouble).reshape(1, 3, 1, 3)
        grid = torch.eye(3, dtype=torch.double)
    else:
        x = torch.randn(1, 2, 1, 3, generator=gen, dtype=torch.cdouble)
        grid = torch.randn(5, 2, generator=gen, dtype=torch.double)
    mask = torch.ones(1, 3, dtype=torch.bool)
    assert torch.autograd.gradcheck(
        lambda z: spatial_log_covariance([z], [mask], grid), (x.requires_grad_(),)
    )


def test_empty_support_and_silent_band_are_distinct_and_safe():
    mask = torch.tensor([[False, False], [True, True]])
    x = torch.zeros(2, 2, 1, 2, dtype=torch.cfloat)
    x[0] = float("nan")
    grid = torch.eye(2)
    out = spatial_log_covariance([x.requires_grad_()], [mask], grid)
    torch.testing.assert_close(out[0], torch.zeros(3))
    torch.testing.assert_close(out[1], torch.tensor([0.1, 1., 0.1]).log())
    out.sum().backward()
    assert torch.equal(x.grad, torch.zeros_like(x))
    with pytest.raises(ValueError, match="valid core"):
        spatial_log_covariance([x], [mask], grid, strict=True)
    with pytest.raises(ValueError, match="Non-finite"):
        spatial_log_covariance([x], [~mask], grid)


def test_shape_errors_and_low_precision_promotion():
    x = torch.tensor([[[[1, 2]], [[3, 4]]]], dtype=torch.bfloat16, requires_grad=True)
    mask = torch.ones(1, 2, dtype=torch.bool)
    grid = torch.eye(2)
    out = spatial_log_covariance([x], [mask], grid)
    out.sum().backward()
    assert out.dtype == torch.float32 and x.grad.isfinite().all()
    with pytest.raises(ValueError, match="mask"):
        spatial_log_covariance([x], [], grid)
    with pytest.raises(ValueError, match="boolean"):
        spatial_log_covariance([x], [mask.long()], grid)
    with pytest.raises(ValueError, match="modes"):
        spatial_log_covariance([x], [mask], torch.eye(3))
    with pytest.raises(ValueError, match="reference basis"):
        spatial_log_covariance([x], [mask], grid * float("nan"))


def test_rank_deficient_grid_cancels_before_gram_product():
    # A large signal confined to the null space should give no spatial power.
    grid = torch.tensor([[1., 2., -3.], [4., -2., -2.]])
    x = torch.full((2, 3, 2, 37), 1e3 + 2e3j, requires_grad=True)
    mask = torch.ones(2, 37, dtype=torch.bool)
    out = spatial_log_covariance([x], [mask], grid)
    torch.testing.assert_close(out, torch.tensor([[.1, 1., .1]]).log().expand(2, -1))
    out.sum().backward()
    assert torch.equal(x.grad, torch.zeros_like(x))


def test_long_sequence_recomputed_projection_gradient():
    gen = torch.Generator().manual_seed(177)
    basis = torch.randn(19, 4, generator=gen, dtype=torch.double)
    x = torch.randn(2, 4, 16, 1031, generator=gen, dtype=torch.cdouble, requires_grad=True)
    mask = torch.ones(2, 1031, dtype=torch.bool)
    actual = spatial_log_covariance([x], [mask], basis)
    expected = reference([x], [mask], basis)
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
    # Differentiate a direct projection through the stable log to compare
    # the chunked implementation against the unchunked result.
    from Models.covariance import _SymmetricLog

    y = basis.to(x.dtype) @ x.flatten(2)
    gram = (y @ y.mH).real
    gram = gram / gram.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None]
    log_gram = _SymmetricLog.apply(.9 * gram + .1 * torch.eye(19, dtype=torch.double))
    rows, cols = torch.triu_indices(19, 19)
    grad = torch.autograd.grad(actual.sum(), x)[0]
    target_grad = torch.autograd.grad(log_gram[:, rows, cols].sum(), x)[0]
    torch.testing.assert_close(grad, target_grad, rtol=1e-8, atol=1e-11)
