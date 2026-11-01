from dataclasses import dataclass

import torch


@dataclass
class TokenFlat:
    """T-flat: flatten the channel energy of every image token.

    For a token q with D channels, the channel density p_i = q_i^2 / ||q||^2 is moved towards the
    uniform 1/D by lambda, and the result is mapped back with the original norm and signs:

        p' = (1 - lambda) p + lambda / D,      q'_i = sign(q_i) sqrt(p'_i ||q||^2).

    lambda = alpha * schedule(sigma_t) peaks at alpha when sigma_t = rho; kappa sets how sharp the peak is.
    alpha > 0 adds detail, alpha < 0 removes it, alpha = 0 is the baseline.
    """
    alpha: float = 0.0
    rho: float = 0.9
    kappa: float = 40.0

    def strength(self, sigma_t: float) -> float:
        """lambda(alpha, sigma_t) of the time-aware scheduler."""
        s = min(max(sigma_t, 0.0), 1.0)
        return self.alpha * (s / self.rho) ** (self.kappa * self.rho) \
            * ((1 - s) / (1 - self.rho)) ** (self.kappa * (1 - self.rho))

    def __call__(self, q: torch.Tensor, sigma_t: float) -> torch.Tensor:
        """q: (..., D) image tokens. Returns the flattened tokens."""
        energy = q.float().square()                                   # p_i ||q||^2
        energy = energy + self.strength(sigma_t) * (energy.mean(dim=-1, keepdim=True) - energy)
        return (q.sign() * energy.clamp_min(0).sqrt()).to(q.dtype)   # clamp: alpha > 1 can overshoot zero
