# K-Means GPU analysis


Main code is written in the file `kmeans_parallel_red.ipynb`



### For Nvidia Nsight analysis

- Install using following `!pip install -q jupyterlab-nvidia-nsight nvtx`
- Restart your server and session
- Enable Nsight using `%nsys enable --trace=cuda,nvtx`
- Add this in your main cell at start `%%nsys --stats=true`
- A file will be generated, open the file using Nsight Systems software


Following is snapshot of the Nsight output

<img src="https://github.com/computervisionpro/prompt-injection/blob/main/assets/translate-img.png" alt="kmeans" width="600" height="450">


P.S:- This code is a part from the [group project](https://github.com/aniliter-cloud/kmeans-gpu-grp-project) which I worked on in IIT Jodhpur.
