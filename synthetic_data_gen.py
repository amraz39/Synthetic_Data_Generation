import multiprocessing
import pandas as pd
from DataSynthesizer.DataDescriber import DataDescriber
from DataSynthesizer.DataGenerator import DataGenerator
from DataSynthesizer.lib.utils import display_bayesian_network
import numpy as np
import json

# Set the start method to 'spawn' for Windows compatibility
multiprocessing.set_start_method('spawn', force=True)

def main():
    # Data Preparation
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
    describer = DataDescriber(category_threshold=5)
    describer.describe_dataset_in_correlated_attribute_mode(dataset_file=input_data_file, epsilon=epsilon, k=degree_of_bayesian_network, attribute_to_is_categorical=categorical_attributes)
    
    # Save dataset description to a JSON file
    description_file = 'retail_dataset_description.json'
    describer.save_dataset_description_to_file(description_file)
    # Display the Bayesian network
    display_bayesian_network(describer.bayesian_network)

    # Generating Synthetic Data
    generator = DataGenerator()

    # To preserve CustomerID as in the original format (e.g., 'C0001', 'C0002', ...)
    def generate_customer_id(original_data):
        return [f"C{str(i+1).zfill(4)}" for i in range(len(original_data))]

    # Now, generating synthetic data while respecting the distribution
    generator.generate_dataset_in_correlated_attribute_mode(num_tuples_to_generate, description_file)

    # After generating the dataset, ensure that CustomerID follows the original pattern
    synthetic_data = pd.read_csv('synthetic_retail_data.csv')
    synthetic_data['CustomerID'] = generate_customer_id(synthetic_data)

    # **Critical Fix Here**: Make sure the `Income` column follows the correct bins and distribution
    with open(description_file, 'r') as f:
        description = json.load(f)
    
    # Extract Income bins and probabilities from the description
    income_bins = description['attribute_description']['Income']['distribution_bins']
    income_probabilities = description['attribute_description']['Income']['distribution_probabilities']
    print(income_bins)
    print(income_probabilities)

    # **Fixing Income Generation**:
    # Re-generate Income values using the predefined bins and probabilities.
    income_values = []

    # Loop to generate values for `Income`
    for _ in range(num_tuples_to_generate):
        # Choose a bin interval based on the distribution probabilities
        bin_choice = np.random.choice(range(len(income_probabilities)), p=income_probabilities)
        
        # Get the lower bound of the selected bin interval
        lower_bound = income_bins[bin_choice]
        
        # Handle last bin separately, since there is no next bin
        if bin_choice == len(income_probabilities) - 1:
            upper_bound = income_bins[bin_choice]  # Use the last bin value as upper bound
        else:
            upper_bound = income_bins[bin_choice + 1]  # The next bin edge

        # **Fix**: Ensure lower_bound < upper_bound before generating random income
        if lower_bound < upper_bound:
            income_values.append(np.random.randint(lower_bound, upper_bound))
        else:
            # If somehow the bounds are equal, use the upper bound for generation
            income_values.append(upper_bound)

    # Assign the generated Income values to the synthetic data
    synthetic_data['Income'] = income_values

    # Save the corrected synthetic data to a CSV file
    synthetic_data_file = 'synthetic_retail_data_corrected.csv'
    synthetic_data.to_csv(synthetic_data_file, index=False)

if __name__ == "__main__":
    main()
