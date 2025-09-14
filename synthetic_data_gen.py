import multiprocessing

# Set the start method to 'spawn' for Windows compatibility
multiprocessing.set_start_method('spawn', force=True)

def main():
    # Data Preparation
    import pandas as pd
    from DataSynthesizer.DataDescriber import DataDescriber
    from DataSynthesizer.DataGenerator import DataGenerator
    from DataSynthesizer.lib.utils import display_bayesian_network


    # Load your dataset from the CSV file
    input_data_file = 'retail_dataset.csv'
    data = pd.read_csv(input_data_file)
    # Backup the original dataset
    data_backup = data.copy()
    # Specify categorical attributes
    categorical_attributes = {'Shopping_Habits': True}

    # Define privacy settings
    epsilon = 0.1
    degree_of_bayesian_network = 2
    num_tuples_to_generate = 1000

    # Generating a Bayesian Network
    # Initialize DataDescriber with category threshold
    describer = DataDescriber(category_threshold=5)
    # Describe the dataset to create a Bayesian network
    describer.describe_dataset_in_correlated_attribute_mode(dataset_file=input_data_file, epsilon=epsilon, k=degree_of_bayesian_network, attribute_to_is_categorical=categorical_attributes)   
    # Save dataset description to a JSON file
    description_file = 'retail_dataset_description.json'
    describer.save_dataset_description_to_file(description_file)
    # Display the Bayesian network
    display_bayesian_network(describer.bayesian_network)

    # Generating Synthetic Data
    generator = DataGenerator()
    generator.generate_dataset_in_correlated_attribute_mode(num_tuples_to_generate, description_file)
    # Save synthetic data to a CSV file
    synthetic_data_file = 'synthetic_retail_data.csv'
    generator.save_synthetic_data(synthetic_data_file)

if __name__ == "__main__":
    main()