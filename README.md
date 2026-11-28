# K-Means GPU analysis


Main code is written in the file `kmeans_parallel_red.ipynb`, which contains implementation of K-Means clustering which uses CUDA kernels for identifying clusters. A dummy csv file was used as a dataset, which was created using Numpy library.

### CUDA Kernel Architecture

1. **`calculate_clusters`**: Caches all cluster centroids into fast on-chip shared memory (`shared_centroids`), so threads can compute Inertia and assign points without repeated global memory reads.
2. **`cal_centroid_sums`**: Maps each `(cluster, feature_dimension)` pair to a thread block and performs a shared-memory reduction.
3. **`cal_cluster_count`**: Counts points per cluster in parallel using shared-memory tree reduction.
4. **`update_centroids`**: Divides accumulated coordinate sums by cluster counts to compute updated centroids.



## Requirements

* Python 3.10+
* NVIDIA GPU with CUDA Toolkit
* `numpy`, `pandas`, `numba`


### For Nvidia Nsight analysis

- Install using following `!pip install -q jupyterlab-nvidia-nsight nvtx`
- Restart your server and session
- Enable Nsight using `%nsys enable --trace=cuda,nvtx`
- Add this in your main cell at start `%%nsys --stats=true`
- A file will be generated, open the file using Nsight Systems software


Following is snapshot of the Nsight output, which shows how much time each function consumed.

<img src="https://github.com/computervisionpro/kmeans-gpu/blob/main/output/kmeans-output.png" alt="kmeans" width="1000" height="600">


P.S:- This code is a part from the [group project](https://github.com/aniliter-cloud/kmeans-gpu-grp-project) which I worked on in IIT Jodhpur.
