import json
from pathlib import Path
from collections import defaultdict

import torch
from torch.utils.data import DataLoader

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split

from ml.dataset import FilmsDataset
from ml.autoencoders.base import BaseAutoencoder


from ml.config import (
    dataset_dir, 
    dataset_preprocessed_name, 
    pretrained_dir, 
    training_results_dir, 
)


random_state = 42

np.random.seed(random_state)
torch.manual_seed(random_state)
torch.cuda.manual_seed(random_state)


def mean(values: list) -> float:
    assert len(values) != 0
    return sum(values) / len(values)


def train_step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.Device,
    train_loader: torch.utils.data.DataLoader,
) -> tuple[list[float], list[float], list[float]]:
    model.train()

    train_overall_losses = []
    train_reconstruction_losses = []
    train_uniformity_losses = []

    for x in train_loader:
        x = x.to(device)

        x_hat, z = model(x)
        overall_loss, reconstruction_loss, uniformity_loss = model.calc_loss(x, x_hat, z) # type: ignore

        optimizer.zero_grad()
        overall_loss.backward()
        optimizer.step()

        train_overall_losses.append(overall_loss.item())
        train_reconstruction_losses.append(reconstruction_loss.item())
        train_uniformity_losses.append(uniformity_loss.item())

    return train_overall_losses, train_reconstruction_losses, train_uniformity_losses


def test_step(
    model: torch.nn.Module,
    device: torch.Device,
    test_loader: torch.utils.data.DataLoader,
) -> tuple[list[float], list[float], list[float]]:
    model.eval()
    test_overall_losses = []
    test_reconstruction_losses = []
    test_uniformity_losses = []

    for x in test_loader:
        x = x.to(device)

        x_hat, z = model(x)
        overall_loss, reconstruction_loss, uniformity_loss = model.calc_loss(x, x_hat, z) # type: ignore

        test_overall_losses.append(overall_loss.item())
        test_reconstruction_losses.append(reconstruction_loss.item())
        test_uniformity_losses.append(uniformity_loss.item())

    return test_overall_losses, test_reconstruction_losses, test_uniformity_losses


def train(
    model_class: type[BaseAutoencoder],
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    device: torch.Device,
    latent_dim: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    verbose: bool = True
) -> dict[str, list[float]] | None:
    train_dataset = FilmsDataset(X_train)
    test_dataset = FilmsDataset(X_test)

    input_dim = test_dataset[0].shape[0]

    model = model_class(input_dim=input_dim, latent_dim=latent_dim).to(device)
    optimizer = torch.optim.AdamW(params=model.parameters(), lr=lr, weight_decay=weight_decay)

    results = defaultdict(list)
    
    train_loader = DataLoader(
        dataset=train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        pin_memory=True,
    )
    test_loader = DataLoader(
        dataset=test_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        pin_memory=True,
    )

    for epoch in range(1, epochs + 1):
        train_overall_losses, train_reconstruction_losses, train_uniformity_losses = train_step(
            model=model,
            optimizer=optimizer,
            device=device,
            train_loader=train_loader,
        )
        test_overall_losses, test_reconstruction_losses, test_uniformity_losses = test_step(
            model=model,
            device=device,
            test_loader=test_loader,
        )

        results['train_overall_losses'].append(mean(train_overall_losses))
        results['train_reconstruction_losses'].append(mean(train_reconstruction_losses))
        results['train_uniformity_losses'].append(mean(train_uniformity_losses))

        results['test_overall_losses'].append(mean(test_overall_losses))
        results['test_reconstruction_losses'].append(mean(test_reconstruction_losses))
        results['test_uniformity_losses'].append(mean(test_uniformity_losses))

        if verbose:
            print(
                f'Epoch {epoch :4} | '
                
                f'Train Overall: {mean(train_overall_losses):.4f} | '
                f'Train Reconstruction: {mean(train_reconstruction_losses):.4f} | '
                f'Train Uniformity: {mean(train_uniformity_losses):.4f}'
                
                f' Test Overall: {mean(test_overall_losses):.4f} | '
                f'Test Reconstruction: {mean(test_reconstruction_losses):.4f} | '
                f'Test Uniformity: {mean(test_uniformity_losses):.4f}'
            )

    model_save_path = Path(pretrained_dir / f'{model.__class__.__name__}.pth')
    model_save_path.touch()
    torch.save(model.state_dict(), model_save_path)

    with Path(training_results_dir / f'{model.__class__.__name__}.pth').open('w') as file:
        json.dump(results, file)


if __name__ == '__main__':
    from ml.autoencoders.hyperspherical import HypersphericalAutoencoder
    from ml.autoencoders.vanilla import VanillaAutoEncoder

    df = pd.read_pickle(dataset_dir / dataset_preprocessed_name)
    X_train, X_test = train_test_split(df, test_size=0.2, random_state=random_state)

    batch_size = 1024
    latent_dim = 256
    epochs = 50

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train(
        model_class=VanillaAutoEncoder,
        X_train=X_train,
        X_test=X_test,
        device=device,
        latent_dim=256,
        epochs=epochs,
        batch_size=batch_size,
        lr=1e-3,
        weight_decay=0.01,
    )
