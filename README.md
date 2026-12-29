<p align="center">
  <img src="assets/cover.png" alt="Cover: a street made of LiDAR points being squeezed into a small cube" width="100%" />
</p>

# Point Cloud Compression

A comparison of four ways to compress the LiDAR point clouds recorded by a vehicle in a city. The points are already segmented, meaning that each one has a label for the type of object it belongs to.

Developed together with Saverio Cavasin ([@SvrCvs](https://github.com/SvrCvs)).

<p align="center">
  <img src="readme_imgs/task.png" alt="Overview of the compression task" width="800" />
</p>

| Strategy | Code |
| --- | --- |
| [Draco](#1-draco) | [`DRACO.ipynb`](DRACO.ipynb) |
| [DBSCAN clustering](#2-dbscan-clustering) | [`DBSCAN.ipynb`](DBSCAN.ipynb) |
| [Autoencoder](#3-autoencoder) | [`PointNetAutoencoder`](PointNetAutoencoder) |
| [2D projection](#4-2d-projection) | [`2DProjection.ipynb`](2DProjection.ipynb) |

## Dataset

We use [SELMA](https://scanlab.dei.unipd.it/selma-dataset/) [1], which contains data from three LiDARs mounted on a vehicle in an urban scenario. The sensors are placed as follows:

<p align="center">
  <img src="imgs/sensors.png" alt="Position of the sensors on the vehicle" width="700" />
</p>

This is an example of a segmented point cloud:

<p align="center">
  <img src="readme_imgs/pc.png" alt="Segmented point cloud" width="700" />
</p>

The classes are described on the [dataset page](https://scanlab.dei.unipd.it/selma-dataset/), and [`dataset_analysis.ipynb`](dataset_analysis.ipynb) explores the data.

## Strategies

### 1. Draco

Draco is Google's library to compress 3D meshes and point clouds. We use it through the Python wrapper DracoPy [2].

<p align="center">
  <img src="readme_imgs/draco.png" alt="Results with Draco" width="600" />
</p>

### 2. DBSCAN clustering

DBSCAN is a clustering algorithm based on density. It groups points that have many close neighbours, and marks isolated points in sparse regions as outliers.

<p align="center">
  <img src="readme_imgs/dbscan.png" alt="Results with DBSCAN" width="600" />
</p>

### 3. Autoencoder

The encoder compresses the input into a smaller representation, and the decoder rebuilds the point cloud from it. The network is trained to keep the reconstruction as close as possible to the original.

<p align="center">
  <img src="readme_imgs/net.png" alt="Architecture of the autoencoder" width="300" />
</p>

We train on 400 point clouds per class and test on 100 per class:

<p align="center">
  <img src="readme_imgs/train.png" alt="Training and test results" width="800" />
</p>

Some examples of reconstruction:

<p align="center">
  <img src="readme_imgs/rec.png" alt="Original and reconstructed point clouds" width="800" />
</p>

### 4. 2D projection

The last strategy follows the idea in [3] and [4]. We convert the points from Cartesian to spherical coordinates, then project them onto a 2D grid of fixed size. The result can be compressed like an image.

<p align="center">
  <img src="readme_imgs/img.png" alt="Point clouds projected on a 2D grid" width="600" />
</p>

## References

1. P. Testolina, F. Barbato, U. Michieli, M. Giordani, P. Zanuttigh and M. Zorzi. *SELMA: SEmantic Large-scale Multimodal Acquisitions in Variable Weather, Daytime and Viewpoints*, 2022.
2. *DracoPy*, a Python wrapper for Google's Draco mesh compression library. [github.com/seung-lab/DracoPy](https://github.com/seung-lab/DracoPy)
3. C. Tu, E. Takeuchi, A. Carballo and K. Takeda. *Point Cloud Compression for 3D LiDAR Sensor using Recurrent Neural Network with Residual Blocks*. ICRA 2019, pages 3274-3280.
4. F. Nardo, D. Peressoni, P. Testolina, M. Giordani and A. Zanella. *Point Cloud Compression for Efficient Data Broadcasting: A Performance Comparison*, 2022.

## License

Released under the [MIT License](LICENSE).
