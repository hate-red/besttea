import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.autoencoders.base import BaseAutoencoder


class HypersphericalAutoencoder(BaseAutoencoder):
    def __init__(self, input_dim: int, latent_dim: int):
        super().__init__(input_dim=input_dim, latent_dim=latent_dim)

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.GELU(),
            nn.Linear(1024, 512),
            nn.GELU(),
            nn.Linear(512, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.GELU(),
            nn.Linear(512, 1024),
            nn.GELU(),
            nn.Linear(1024, input_dim)
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        z_norm = F.normalize(z, p=2, dim=-1)
        return z_norm

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        return self.decode(z), z

    def _uniformity_loss(self, z, t=2.0):
        if z.shape[0] < 2:
            return z.new_zeros(())

        distances = torch.pdist(z, p=2).square()

        return (
            torch.logsumexp(-t * distances, dim=0)
            - math.log(distances.numel())
        )

    def calc_loss(
        self, 
        x: torch.Tensor, 
        x_hat: torch.Tensor, 
        z: torch.Tensor, 
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Calculates MSE reconstruction loss with uniformity regularization.

        Returns:
            :overall_loss: Reconstruction loss with penalty for uniformiry
            :reconstruction_loss: MSE loss between input and output
            :uniformity_loss: Forces representation to occupy hypersphere evenly   
        """
        reconstruction_loss = F.mse_loss(x_hat, x)
        uniformity_loss = self._uniformity_loss(z)

        overall_loss = reconstruction_loss + 0.1 * uniformity_loss
        return overall_loss, reconstruction_loss, uniformity_loss
