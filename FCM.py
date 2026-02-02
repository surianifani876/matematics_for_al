import pandas as pd
import numpy as np

# -----------------------------
# 1️⃣ Buat Dataset 50 Mahasiswa (UTS & UAS)
# -----------------------------
np.random.seed(42)

df = pd.DataFrame({
    "No": range(1, 51),
    "Nama": [f"Mhs{i}" for i in range(1, 51)],
    "UTS": np.random.randint(50, 101, 50),
    "UAS": np.random.randint(50, 101, 50)
})

X = df[['UTS', 'UAS']].values
n = X.shape[0]

# -----------------------------
# 2️⃣ Parameter FCM
# -----------------------------
c = 2          # jumlah cluster
m = 2          # pangkat fuzziness
max_iter = 5   # jumlah iterasi

# Inisialisasi keanggotaan acak
U = np.random.rand(n, c)
U = U / np.sum(U, axis=1, keepdims=True)

# -----------------------------
# 3️⃣ Iterasi FCM & Simpan ke Excel (pakai with statement)
# -----------------------------
with pd.ExcelWriter("Hasil_FCM_50Mahasiswa_StepByStep.xlsx", engine="openpyxl") as writer:
    
    for iteration in range(max_iter):
        print(f"\n================== Iterasi {iteration+1} ==================")
        
        # 3a. Hitung centroid
        centroids = np.zeros((c, X.shape[1]))
        print("\n-- Menghitung Centroid --")
        for j in range(c):
            numerator = np.sum((U[:, j][:, np.newaxis] ** m) * X, axis=0)
            denominator = np.sum(U[:, j] ** m)
            centroids[j] = numerator / denominator
            print(f"C{j+1} = Σ(u_ij^m * X_i) / Σ(u_ij^m) = {centroids[j]}")
        
        # 3b. Hitung jarak Euclidean
        dist = np.zeros((n, c))
        print("\n-- Menghitung Jarak Euclidean tiap mahasiswa ke setiap cluster --")
        for j in range(c):
            dist[:, j] = np.linalg.norm(X - centroids[j], axis=1)
        for i in range(n):
            print(f"{df.loc[i,'Nama']}: d_C1={dist[i,0]:.2f}, d_C2={dist[i,1]:.2f}")
        
        # 3c. Update keanggotaan fuzzy
        print("\n-- Menghitung Keanggotaan Fuzzy U_C1 & U_C2 --")
        for i in range(n):
            for j in range(c):
                denom = sum((dist[i, j] / dist[i, k]) ** (2/(m-1)) for k in range(c))
                U[i, j] = 1 / denom
            print(f"{df.loc[i,'Nama']}: U_C1={U[i,0]:.4f}, U_C2={U[i,1]:.4f}")
        
        # 3d. Tentukan cluster dominan
        print("\n-- Menentukan Cluster Dominan tiap mahasiswa --")
        for i in range(n):
            cluster_dom = np.argmax(U[i])
            print(f"{df.loc[i,'Nama']}: Cluster Dominan = C{cluster_dom+1}")
        
        # 3e. Simpan hasil iterasi ke Excel
        df_iter = df.copy()
        df_iter['Centroid_C1_X'] = centroids[0][0]
        df_iter['Centroid_C1_Y'] = centroids[0][1]
        df_iter['Centroid_C2_X'] = centroids[1][0]
        df_iter['Centroid_C2_Y'] = centroids[1][1]
        for j in range(c):
            df_iter[f'Dist_C{j+1}'] = dist[:, j]
            df_iter[f'U_C{j+1}'] = U[:, j]
        df_iter['Cluster'] = np.argmax(U, axis=1)
        
        sheet_name = f"Iterasi{iteration+1}"
        df_iter.to_excel(writer, sheet_name=sheet_name, index=False)

# -----------------------------
# 4️⃣ Tampilkan hasil akhir
# -----------------------------
df['Cluster'] = np.argmax(U, axis=1)
df['U_C1'] = U[:,0]
df['U_C2'] = U[:,1]

print("\nHasil akhir semua 50 mahasiswa:")
print(df)
print("\nSemua iterasi berhasil disimpan ke Hasil_FCM_50Mahasiswa_StepByStep.xlsx")
