# Machine Learning Notebooks

A collection of Anton Ilin’s Colab work on dimensionality reduction, clustering, anomaly detection, neural networks, and exploratory data analysis. Each entry pairs an exported notebook with selected results from the saved run.

| Notebook | What it covers | Example output |
| --- | --- | --- |
| [MNIST and Swiss roll](notebooks/mnist-pca-and-kernel-pca.ipynb) | Projects 70,000 MNIST digits, reconstructs them with Incremental PCA, and compares Kernel PCA projections on a synthetic Swiss roll. | [MNIST projection](figures/mnist-pca-and-kernel-pca/mnist-pca.webp) |
| [K-means and DBSCAN](notebooks/olivetti-kmeans-and-dbscan.ipynb) | Uses PCA features from the Olivetti benchmark, searches cluster counts by silhouette, and inspects DBSCAN neighborhood distances. | [Silhouette sweep](figures/olivetti-kmeans-and-dbscan/kmeans-silhouette.webp) |
| [Ward clustering and Gaussian mixtures](notebooks/olivetti-gmm-anomaly-detection.ipynb) | Compares GMM covariance types with AIC and BIC, then uses held-out likelihoods to study rotation, flipping, and darkening. | [Anomaly scores](figures/olivetti-gmm-anomaly-detection/gmm-anomaly-scores.webp) |
| [Perceptron, ADALINE and dense networks](notebooks/perceptron-adaline-and-dense-networks.ipynb) | Implements early neural models, compares robustness under missing and flipped letter pixels, and evaluates small dense networks on a course-provided dataset. | [Pixel corruption experiment](figures/perceptron-adaline-and-dense-networks/pixel-corruption-robustness.webp) |
| [Manual backpropagation and CIFAR-10](notebooks/manual-backprop-and-cifar10.ipynb) | Implements NumPy backpropagation on Iris and compares eight Keras multilayer perceptrons on CIFAR-10 with a fixed train/validation split. The selected network reached 46.96% accuracy on the untouched test set in the saved run. | [CIFAR-10 confusion matrix](figures/manual-backprop-and-cifar10/cifar10-confusion-matrix.webp) |
| [Toronto KSI data quality](notebooks/toronto-ksi-data-quality.ipynb) | Anton’s analysis for a group project. Converts repeated person records into collision-level observations and audits missingness, class imbalance, and categorical associations. | [Collision-level class balance](figures/toronto-ksi-data-quality/ksi-class-balance.webp) |

## Run in Colab

1. Download a `.ipynb` from `notebooks/` and open it through **File → Upload notebook** in Colab. Use a Python kernel. The scikit-learn experiments use NumPy, pandas, Matplotlib, SciPy, and scikit-learn. KSI also uses Seaborn. The neural-network notebooks use TensorFlow/Keras.
2. Run cells top to bottom. The MNIST and Olivetti notebooks fetch their benchmark data. Keras fetches CIFAR-10. The GMM search fits many models, so allow extra runtime.
3. Bring your own authorized course inputs for the runs that need them. The perceptron/dense-network notebook expects `hepatitis_training_data.json` and `hepatitis_testing_data.json` in the runtime root. The manual-backpropagation notebook expects `training.json` and `test.json` for its Iris section (in `data/` or uploaded through Colab). For KSI, provide the matching dataset snapshot as `ksi.csv`. A current release can differ from the archived class analysis. [Toronto Open Data KSI](https://open.toronto.ca/dataset/ksi/)

The notebooks have been checked for valid structure and Python syntax. Figures and reported metrics come from saved Colab outputs. Course datasets and model weights are omitted. The archived runs have not been repeated in a fresh runtime.
