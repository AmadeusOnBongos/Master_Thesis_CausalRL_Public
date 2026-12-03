import pandas as pd
import matplotlib.pyplot as plt
import os

script_dir = os.path.dirname(os.path.abspath(__file__))
csv_dir = os.path.join(script_dir, "Results")
save_dir = os.path.join(csv_dir, "Plots")

# Create the save directory if it doesn't exist
os.makedirs(save_dir, exist_ok=True)

# Get list of all CSV files in the current directory
csv_files = [f for f in os.listdir(csv_dir) if f.endswith(".csv")]
print(f"Found {len(csv_files)} CSV files: {csv_files}")

# Define colors for each plot
colors = plt.cm.tab10(range(len(csv_files)))

# Plot each CSV file
for idx, csv_file in enumerate(csv_files):
    df = pd.read_csv(os.path.join(csv_dir, csv_file))
    
    plt.figure()
    plt.plot(df["Step"], df["Value"], color=colors[idx % 4], linewidth = 2)
    plt.xlabel("Training Steps")
    plt.ylabel("Mean Episode Reward")
    plt.title(f"{csv_file.replace('.csv', '')}")
    
    # save the plot as PNG with the same name as the CSV file
    png_file = csv_file.replace(".csv", ".png")
    plt.savefig(os.path.join(save_dir, png_file))
    plt.close()
