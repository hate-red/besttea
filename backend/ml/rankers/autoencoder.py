import numpy as np
import pandas as pd
import torch

from ml.autoencoders.base import BaseAutoencoder
from ml.config import pretrained_dir
from ml.dataset import df_to_numpy
from ml.rankers.base import BaseRanker
from ml.rankers.knn import KNNRanker


class AutoEncoderRanker(BaseRanker):
    """Find neighbours in the latent space of a pretrained autoencoder."""

    def __init__(
        self,
        model_class: type[BaseAutoencoder],
        device: torch.device,
        latent_dim: int,
        input_dim: int,
    ) -> None:
        super().__init__()

        self.device = device
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self._knn = KNNRanker()

        state_dict = torch.load(
            pretrained_dir / f'{model_class.__name__}.pth',
            map_location=device,
            weights_only=True,
        )

        self.model = model_class(input_dim=input_dim, latent_dim=latent_dim).to(device)
        self.model.load_state_dict(state_dict)
        self.model.eval()


    @torch.inference_mode()
    def encode(self, films: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Encode a preprocessed DataFrame or its dense feature matrix, in row order."""
        if len(films) == 0:
            return np.empty((0, self.latent_dim), dtype=np.float32)

        batch_size = 1024
        embeddings = []
        for start in range(0, len(films), batch_size):
            rows = slice(start, start + batch_size)
            batch = df_to_numpy(films.iloc[rows]) if isinstance(films, pd.DataFrame) else films[rows]
            if batch.ndim != 2 or batch.shape[1] != self.input_dim:
                raise ValueError(f'Expected {self.input_dim} features per film, got shape {batch.shape}')
            features = torch.from_numpy(np.ascontiguousarray(batch, dtype=np.float32)).to(self.device)
            embeddings.append(self.model.encode(features).cpu().numpy())

        return embeddings[0] if len(embeddings) == 1 else np.concatenate(embeddings)


    def rank(
        self,
        queries: pd.DataFrame | np.ndarray,
        documents: pd.DataFrame | np.ndarray,
        k: int = 5,
    ) -> np.ndarray:
        """Encode preprocessed films and return positions for documents.iloc."""
        if k <= 0 or len(queries) == 0 or len(documents) == 0:
            return np.empty(0, dtype=np.intp)

        query_embeddings = self.encode(queries)
        document_embeddings = self.encode(documents)

        return self._knn.rank(query_embeddings, document_embeddings, k)


if __name__ == '__main__':
    import time

    from ml.autoencoders.hyperspherical import HypersphericalAutoencoder
    from ml.config import dataset_cleaned_name, dataset_dir, dataset_preprocessed_name

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    predictor = AutoEncoderRanker(model_class=HypersphericalAutoencoder, device=device, latent_dim=256, input_dim=2411)

    df: pd.DataFrame = pd.read_pickle(dataset_dir / dataset_preprocessed_name)
    df_cleaned: pd.DataFrame = pd.read_pickle(dataset_dir / dataset_cleaned_name)
    
    start_time = time.time()

    result = predictor.rank(df.loc[['472027']], df.drop('472027'))

    print(df_cleaned.iloc[result]['title'].head())

    print(time.time() - start_time)