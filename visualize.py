# visualize.py
import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for Windows
import matplotlib.pyplot as plt
import subprocess

def main():
    # Paths
    input_csv = "results/anomalies_report.csv"
    output_dir = "results/plots/"
    os.makedirs(output_dir, exist_ok=True)

    # Load anomaly report
    df = pd.read_csv(input_csv)
    print("Report loaded:")
    print(df.head())

    # Convert timestamp to datetime
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    # -------------------------------
    # 1️⃣ Reconstruction Error Plot
    # -------------------------------
    plt.figure(figsize=(12,5))
    plt.plot(df['timestamp'], df['recon_error'], label='Reconstruction Error')
    
    anomalies = df[df['is_anomaly'] == 1]
    if not anomalies.empty:
        plt.scatter(anomalies['timestamp'], anomalies['recon_error'], color='red', label='Anomaly', zorder=5)
    
    plt.xlabel('Time')
    plt.ylabel('Reconstruction Error')
    plt.title('Reconstruction Error over Time')
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    recon_file = os.path.join(output_dir, "reconstruction_errors.png")
    plt.savefig(recon_file, dpi=300)
    plt.close()

    # -------------------------------
    # 2️⃣ Vital Sign Plots
    # -------------------------------
    vitals = ['heart_rate','spo2','sys_bp','dia_bp','resp_rate']
    for vital in vitals:
        if vital not in df.columns:
            print(f"Warning: {vital} not found in CSV, skipping plot.")
            continue
        plt.figure(figsize=(12,5))
        plt.plot(df['timestamp'], df[vital], label=vital)
        if not anomalies.empty:
            plt.scatter(anomalies['timestamp'], anomalies[vital], color='red', label='Anomaly', zorder=5)
        plt.xlabel('Time')
        plt.ylabel(vital)
        plt.title(f'{vital} over Time with Anomalies')
        plt.legend()
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"{vital}.png"), dpi=300)
        plt.close()

    print(f"All plots saved in '{output_dir}' successfully!")

    # -------------------------------
    # 3️⃣ Open all PNGs automatically
    # -------------------------------
    png_files = [f for f in os.listdir(output_dir) if f.endswith(".png")]
    for file in png_files:
        filepath = os.path.join(output_dir, file)
        print(f"Opening {filepath}...")
        subprocess.run(['start', '', filepath], shell=True)

if __name__ == "__main__":
    main()

