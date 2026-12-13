import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.autoencoders.base import BaseAutoencoder


class VanillaAutoEncoder(BaseAutoencoder):
    def __init__(self, input_dim: int, latent_dim: int) -> None:
        super().__init__(input_dim=input_dim, latent_dim=latent_dim)

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, input_dim),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        return self.decode(z), z

    def calc_loss(
        self, 
        x: torch.Tensor, 
        x_hat: torch.Tensor, 
        z: torch.Tensor, 
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Calculates MSE reconstruction loss. No uniformity regularization.

        Returns:
            :overall_loss: Reconstruction loss with penalty for uniformiry
            :reconstruction_loss: MSE loss between input and output
            :uniformity_loss: torch.zeros_like(reconstruction_loss) 
        """
        reconstruction_loss = F.mse_loss(x_hat, x)
        uniformity_loss = torch.zeros_like(reconstruction_loss)

        overall_loss = reconstruction_loss
        return overall_loss, reconstruction_loss, uniformity_loss
