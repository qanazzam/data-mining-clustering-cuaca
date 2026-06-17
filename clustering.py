import pandas as pd
import numpy as np
import hdbscan 
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import davies_bouldin_score

# -------------------------------------------------------------------
# 1. PERSIAPAN DATA (Sama seperti sebelumnya)
# -------------------------------------------------------------------
NAMA_FILE = 'archive (1).csv'

print("1. Memuat dan Membersihkan Data...")
try:
    # Gunakan .copy() untuk memastikan operasi di masa depan aman
    data = pd.read_csv(NAMA_FILE)
    features = data[[
        'hourly__temperature_2m',
        'hourly__relative_humidity_2m',
        'hourly__wind_speed_10m'
    ]].copy() 
except FileNotFoundError:
    print(f"Error: File '{NAMA_FILE}' tidak ditemukan.")
    exit()

# Normalisasi
scaler = StandardScaler()
data_scaled = scaler.fit_transform(features)

# -------------------------------------------------------------------
# 2. ANALISIS SENSITIVITAS (Looping Parameter) - TETAP DIJAGA
# -------------------------------------------------------------------
print("2. Menjalankan Analisis Sensitivitas DBI...")
print("   (Ini mungkin memakan waktu beberapa detik...)")

# Rentang parameter yang diuji
param_range = [10, 15, 20, 25, 30, 35, 40, 45, 50]
dbi_scores = []
valid_params = []

for size in param_range:
    # Jalankan HDBSCAN untuk setiap parameter size
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=size,
        min_samples=5, 
        gen_min_span_tree=True
    )
    labels = clusterer.fit_predict(data_scaled)
    
    # Hitung DBI hanya jika terbentuk minimal 2 cluster (selain noise)
    unique_labels = set(labels)
    if -1 in unique_labels:
        unique_labels.remove(-1)
        
    if len(unique_labels) > 1:
        # Filter noise untuk perhitungan DBI yang akurat
        non_noise_mask = labels != -1
        score = davies_bouldin_score(data_scaled[non_noise_mask], labels[non_noise_mask])
        
        dbi_scores.append(score)
        valid_params.append(size)
        print(f"   > Parameter size={size} : DBI = {score:.4f}")
    else:
        print(f"   > Parameter size={size} : Gagal (Hanya 1 cluster)")

# -------------------------------------------------------------------
# 3. FINAL CLUSTERING & PLOTTING SCATTER PLOT
# -------------------------------------------------------------------
TARGET_SIZE = 20 # Parameter optimal yang dipilih (min_cluster_size=20)

print("\n3. Menjalankan HDBSCAN dengan Parameter Optimal (Size=20)...")

# Jalankan HDBSCAN untuk parameter optimal
final_clusterer = hdbscan.HDBSCAN(
    min_cluster_size=TARGET_SIZE,
    min_samples=5,
    gen_min_span_tree=True
)
final_labels = final_clusterer.fit_predict(data_scaled)

# Tambahkan label cluster ke DataFrame asli untuk visualisasi yang mudah diinterpretasi
features['Cluster'] = final_labels
num_clusters = len(set(final_labels)) - (1 if -1 in final_labels else 0)

print(f"   > Jumlah Cluster Terbentuk (Tidak Termasuk Noise): {num_clusters}")

print("4. Membuat Scatter Plot Hasil Clustering (Suhu vs Kelembaban)...")

plt.figure(figsize=(12, 8))
sns.set_style("whitegrid")

# Mengatur palet warna: 'lightgray' untuk Noise (-1), sisanya dari palet 'tab10'
palette = sns.color_palette('tab10', n_colors=max(0, num_clusters))
colors = ['lightgray'] + list(palette) 

# Pilihan Fitur untuk Plot
x_feature = 'hourly__temperature_2m'
y_feature = 'hourly__relative_humidity_2m'

# Buat Scatter Plot menggunakan Seaborn
sns.scatterplot(
    x=x_feature, 
    y=y_feature, 
    hue='Cluster', 
    data=features, 
    palette=colors,
    legend='full',
    alpha=0.8,
    s=70 # Ukuran titik
)

# Kustomisasi Legend untuk label yang lebih jelas
handles, labels = plt.gca().get_legend_handles_labels()

# Urutkan label agar Noise (-1) muncul pertama, diikuti Cluster 0, 1, 2, dst.
sorted_labels_indices = sorted(range(len(labels)), 
                               key=lambda i: int(labels[i]) if labels[i].lstrip('-').isdigit() else float('inf'))

new_handles = [handles[i] for i in sorted_labels_indices]
new_labels = []
for i in sorted_labels_indices:
    l = labels[i]
    if l == '-1':
        new_labels.append('Noise (-1)')
    else:
        new_labels.append(f'Cluster {l}')


plt.legend(new_handles, new_labels, title="HDBSCAN Cluster", loc='upper right')

# Dekorasi
plt.title(f'Hasil HDBSCAN: {x_feature.replace("hourly__", "").replace("_", " ").title()} vs {y_feature.replace("hourly__", "").replace("_", " ").title()}', fontsize=16, pad=15)
plt.xlabel(x_feature.replace("hourly__", "").replace("_", " ").title(), fontsize=12)
plt.ylabel(y_feature.replace("hourly__", "").replace("_", " ").title(), fontsize=12)
plt.grid(True, linestyle='--', alpha=0.5)

# Simpan
nama_gambar_scatter = 'scatter_plot_hdbscan_suhu_kelembaban.png'
plt.tight_layout()
plt.savefig(nama_gambar_scatter, dpi=300)
print(f"\nSUKSES! Scatter Plot telah disimpan sebagai '{nama_gambar_scatter}'")
plt.show()