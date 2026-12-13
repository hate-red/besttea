from pathlib import Path


module_dir = Path(__file__).parent

dataset_dir = module_dir / 'dataset'

# raw dataset
dataset_name = 'films.csv'

# dataset without duplicates and NA values 
# but not suitable for model training
dataset_cleaned_name = 'films_cleaned.pickle'

# dataset with text values encoded, categorical values encoded,
# and numerical values normalized
dataset_preprocessed_name = 'films_preprocessed.pickle'

# cleaned dataset with embedding column for db storage
dataset_with_embeddings_name = 'films_with_embeddings.pickle'

# dataset with columns from cleaned and preprocessed ones 
dataset_concatenated_name = 'films_concatenated.pickle'

pretrained_dir = module_dir / 'pretrained'

training_results_dir = module_dir / 'training_results'
