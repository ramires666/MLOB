"""
Финальная проверка именно тех компонентов, которые будут использоваться в пайплайне.
"""
print("=== Checking GPU Components for ML Pipeline ===")

# 1. CuPy (замена numpy для feature engineering)
try:
    import cupy as cp
    a = cp.zeros((1000, 20), dtype=cp.float32)
    print(f"✅ cupy.zeros: OK  shape={a.shape}")
except Exception as e:
    print(f"❌ cupy: {e}")

# 2. cuml.preprocessing.StandardScaler (скейлинг фичей на GPU)
try:
    from cuml.preprocessing import StandardScaler as cu_StandardScaler
    import numpy as np
    import cupy as cp
    scaler = cu_StandardScaler()
    X = cp.array(np.random.randn(100, 5).astype('float32'))
    scaler.fit(X)
    Xt = scaler.transform(X)
    print(f"✅ cuml.preprocessing.StandardScaler: OK  output shape={Xt.shape}")
except Exception as e:
    print(f"❌ cuml.preprocessing.StandardScaler: {e}")

# 3. cuml.cluster.KMeans (для CBLOF кластеризации)
try:
    from cuml.cluster import KMeans as cu_KMeans
    import cupy as cp
    km = cu_KMeans(n_clusters=8, random_state=42)
    X = cp.random.randn(500, 5).astype('float32')
    km.fit(X)
    labels = km.labels_
    print(f"✅ cuml.cluster.KMeans: OK  clusters={int(labels.max())+1}")
except Exception as e:
    print(f"❌ cuml.cluster.KMeans: {e}")

# 4. numba.cuda kernel (вычисление временных лагов)
try:
    from numba import cuda
    import numpy as np
    @cuda.jit
    def dummy_kernel(arr, out):
        i = cuda.grid(1)
        if i < arr.size:
            out[i] = arr[i] * 2.0
    arr = np.ones(256, dtype=np.float64)
    out = np.zeros_like(arr)
    dummy_kernel[4, 64](arr, out)
    cuda.synchronize()
    assert out[0] == 2.0
    print(f"✅ numba.cuda @cuda.jit kernel: OK")
except Exception as e:
    print(f"❌ numba.cuda: {e}")

print("\n=== Done ===")
