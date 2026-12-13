from torch.utils.data import Dataset
import pandas as pd
import numpy as np


def df_to_numpy(df: pd.DataFrame) -> np.ndarray:
    numeric_df = df.select_dtypes(include='number')
    array_df = df.select_dtypes(include='object')

    if array_df.shape[1] == 0:
        return numeric_df.to_numpy(dtype=np.float32, copy=True)

    numeric_data = numeric_df.to_numpy()
    array_data = np.array([
        *array_df.apply(lambda x: np.concatenate(x.to_numpy()), axis=1)
    ])

    np_array = np.concatenate((numeric_data, array_data), axis=1, dtype=np.float32)
    return np_array


class FilmsDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.data = df_to_numpy(df)

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx) -> np.ndarray:
        return self.data[idx]
