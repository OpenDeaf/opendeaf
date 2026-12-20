"""Full-utterance and streaming inference must respect the same checkpoint contract."""
import pytest
import torch

from opendeaf_motion.cfm import CFMConfig, ChunkFlowMatchingHead


def head(**config):
    return ChunkFlowMatchingHead(CFMConfig(
        mode="euclidean_fk", latent_dim=32, cond_dim=16, d_model=32, d_ff=64,
        num_layers=1, n_heads=2, **config,
    )).eval()


def trace(net, method, monkeypatch):
    fn = getattr(net, method)
    calls = []

    def record(state, time, *args, **kwargs):
        calls.append((len(state), round(float(time[0]), 6), kwargs.get("step_size")))
        return fn(state, time, *args, **kwargs)

    monkeypatch.setattr(net, method, record)
    return calls


@pytest.mark.parametrize(("requested", "effective"), [(10, 4), (8, 4), (4, 4), (2, 2)])
def test_full_distilled_sampling_uses_baked_guidance_and_euler_step(monkeypatch, requested, effective):
    torch.manual_seed(1974)
    net = head(use_shortcut_step_embed=True, shortcut_distilled_cfg=True, shortcut_default_steps=4)
    torch.nn.init.normal_(net.step_size_mlp[2].weight, std=.01)
    full = trace(net, "forward", monkeypatch)
    cached = trace(net, "forward_chunk_cached", monkeypatch)
    caption = torch.randn(1, 4, 16)
    args = dict(duration_frames=6, num_steps=requested, solver="midpoint", cfg_scales=(1.6, 3.2, 3.2, 2.2))
    direct = net.sample(caption, **args, generator=torch.Generator().manual_seed(61))
    first, cache = net.sample_chunk_cached(caption, 6, **args, generator=torch.Generator().manual_seed(61))
    expected = [(1, round(i/effective, 6), 1/effective) for i in range(effective)]
    assert full == cached == expected
    assert cache.uncond is None
    torch.testing.assert_close(direct.latents, first.latents, rtol=1e-5, atol=1e-6)

    # No classifier-free gain remains to be chosen by a caller of a distilled model.
    unscaled = net.sample(caption, num_steps=effective, solver="euler", duration_frames=6,
                          cfg_scales=(1.,)*4, generator=torch.Generator().manual_seed(61))
    torch.testing.assert_close(direct.latents, unscaled.latents, rtol=0, atol=0)


@pytest.mark.parametrize("with_step", [False, True])
def test_non_distilled_models_keep_midpoint_and_cfg(monkeypatch, with_step):
    net = head(use_shortcut_step_embed=with_step)
    full = trace(net, "forward", monkeypatch)
    net.sample(torch.randn(1, 3, 16), num_steps=10, duration_frames=5, solver="midpoint")
    assert len(full) == 20
    assert [n for n, _, _ in full] == [1, 1] + [2]*18
    assert all(h == (.1 if with_step else None) for _, _, h in full)


@pytest.mark.parametrize("bad", [0, -1, 2.5, True])
def test_invalid_distilled_step_count_is_rejected_by_both_samplers(bad):
    net = head(use_shortcut_step_embed=True, shortcut_distilled_cfg=True, shortcut_default_steps=bad)
    cond = torch.randn(1, 3, 16)
    with pytest.raises(ValueError, match="shortcut_default_steps"):
        net.sample(cond, duration_frames=4)
    with pytest.raises(ValueError, match="shortcut_default_steps"):
        net.sample_chunk_cached(cond, 4, duration_frames=4)
