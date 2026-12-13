from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class BaseAutoencoder(nn.Module, ABC):
    def __init__(self, input_dim: int, latent_dim: int):
        super().__init__()

    @abstractmethod
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pass

    @abstractmethod
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        pass

    @abstractmethod
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pass

    @abstractmethod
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
        pass