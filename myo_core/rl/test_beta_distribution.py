"""Run: .venv/Scripts/python.exe -m myo_core.rl.test_beta_distribution"""
import torch

from myo_core.rl.beta_distribution import BetaDistribution, to_excitation


def main() -> None:
    torch.manual_seed(0)
    d = BetaDistribution(206)
    mu = 3 * torch.randn(512, 206)                 # includes deeply "saturated" means
    d.update(mu)
    assert torch.equal(d.deterministic_output(mu), mu)
    a = d.sample()
    x = to_excitation(a)
    assert ((x > 0) & (x < 1)).all() and torch.isfinite(d.log_prob(a)).all()
    # mode of the Beta = old deterministic excitation
    al, be = d.params
    mode = (al - 1) / (al + be - 2)
    assert torch.allclose(mode, to_excitation(mu), atol=1e-5)
    # samples concentrate around the mode, and the noise is bounded in excitation units
    xs = to_excitation(torch.stack([d.sample() for _ in range(200)]))
    assert (xs.std(0).median() < 0.12), xs.std(0).median()
    assert torch.allclose(d.kl_divergence(d.params, d.params), torch.zeros(512), atol=1e-5)
    # gradients reach both the mean and the concentration
    mu.requires_grad_(True)
    d.update(mu)
    (d.log_prob(a.detach()).mean() + d.entropy.mean()).backward()
    assert mu.grad.abs().sum() > 0 and d.log_concentration.grad.abs().sum() > 0
    print("ok: median excitation noise", round(float(xs.std(0).median()), 3))


if __name__ == "__main__":
    main()
