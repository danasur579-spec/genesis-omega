"""Unit & Causality Verification Tests for Genesis-Omega (19,898 params, O(1) state)."""

from __future__ import annotations

import torch
from genesis_omega import (
    GenesisOmegaLM,
    HadamardBitNibbleCodec,
    blelloch_signed_mingru,
    build_genesis_omega_20k,
    chunkwise_wy_deltanet,
    spin4_biquat_scan,
)


def test_parameter_budget_and_state_footprint():
    m = build_genesis_omega_20k()
    assert m.param_count() == 19_898
    assert m.param_count() <= 20_000
    assert 10.0 < m.state_kb() < 20.0


def test_strict_causality_and_gradients():
    torch.manual_seed(0)
    m = build_genesis_omega_20k()
    m.eval()
    x1 = torch.randint(0, 256, (2, 32))
    x2 = x1.clone()
    x2[:, 17:] = (x2[:, 17:] + 29) % 256
    with torch.no_grad():
        y1 = m.forward_logits(x1)
        y2 = m.forward_logits(x2)
    assert float((y1[:, :17] - y2[:, :17]).abs().max().item()) < 1e-5
    assert float((y1[:, 17:] - y2[:, 17:]).abs().max().item()) > 1e-3

    m.train()
    loss = m.forward_loss(x1, x2)
    loss.backward()
    assert torch.isfinite(loss)
    grad_ok = sum(1 for p in m.parameters() if p.grad is not None and torch.isfinite(p.grad).all())
    assert grad_ok == sum(1 for _ in m.parameters())


def test_hadamard_codec_full_rank():
    codec = HadamardBitNibbleCodec(d_model=40)
    tbl = codec.effective_table()
    assert tbl.shape == (256, 40)
    assert int(torch.linalg.matrix_rank(tbl.float()).item()) == 40


def test_parallel_scans_exact_parity():
    torch.manual_seed(1)
    B, T, Q = 2, 19, 3
    p = torch.nn.functional.normalize(torch.randn(B, T, Q, 4), dim=-1)
    q = torch.nn.functional.normalize(torch.randn(B, T, Q, 4), dim=-1)
    g = torch.sigmoid(torch.randn(B, T, Q, 1))
    u = torch.nn.functional.normalize(torch.randn(B, T, Q, 4), dim=-1)
    y_par = spin4_biquat_scan(p, q, g, u)
    assert y_par.shape == (B, T, Q, 4) and torch.isfinite(y_par).all()

    u2 = torch.randn(B, T, 16)
    p1 = torch.randn(B, T, 16)
    y_mg = blelloch_signed_mingru(u2, p1)
    h = torch.zeros(B, 16)
    ref = []
    for t in range(T):
        a = torch.tanh(p1[:, t])
        h = a * h + (1.0 - torch.sqrt(a * a + 1e-8)) * u2[:, t]
        ref.append(h)
    assert float((y_mg - torch.stack(ref, dim=1)).abs().max().item()) < 1e-5

    # Exact parity of chunkwise WY DeltaNet vs step-by-step recurrence
    H, Dk, Dv = 2, 12, 6
    qn = torch.nn.functional.normalize(torch.randn(B, T, H, Dk), dim=-1)
    kn = torch.nn.functional.normalize(torch.randn(B, T, H, Dk), dim=-1)
    vn = torch.randn(B, T, H, Dv)
    lam = 0.5 + 0.45 * torch.rand(B, T, H)
    beta = 1.8 * torch.rand(B, T, H)
    y_wy = chunkwise_wy_deltanet(qn, kn, vn, lam, beta, chunk_size=8)
    S = torch.zeros(B, H, Dv, Dk)
    ys = []
    for t in range(T):
        S = S * lam[:, t, :, None, None]
        sk = torch.einsum("bhvd,bhd->bhv", S, kn[:, t])
        S = S + torch.einsum("bhv,bhd->bhvd", beta[:, t, :, None] * (vn[:, t] - sk), kn[:, t])
        ys.append(torch.einsum("bhvd,bhd->bhv", S, qn[:, t]))
    assert float((y_wy - torch.stack(ys, dim=1)).abs().max().item()) < 2e-5
