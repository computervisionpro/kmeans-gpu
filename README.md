# K-Means GPU analysis


Main code is written in the file `kmeans_parallel_red.ipynb`, which contains implementation of K-Means clustering which uses CUDA kernels for identifying clusters. A dummy csv file was used as a dataset, which was created using numpy



### For Nvidia Nsight analysis

- Install using following `!pip install -q jupyterlab-nvidia-nsight nvtx`
- Restart your server and session
- Enable Nsight using `%nsys enable --trace=cuda,nvtx`
- Add this in your main cell at start `%%nsys --stats=true`
- A file will be generated, open the file using Nsight Systems software


Following is snapshot of the Nsight output, which shows how much time each function consumed.

<img src="https://github.com/computervisionpro/kmeans-gpu/blob/main/output/kmeans-output.png" alt="kmeans" width="1000" height="600">


P.S:- This code is a part from the [group project](https://github.com/aniliter-cloud/kmeans-gpu-grp-project) which I worked on in IIT Jodhpur.
