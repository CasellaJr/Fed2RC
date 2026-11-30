<div align="center">

# Fed2RC - Fed2RC<sup>+</sup> - MiniFed2RC
Bruno Casella, Samuele Fonio, Lorenzo Sciandra, Claudio Gallicchio, Marco Aldinucci, Mirko Polato and Roberto Esposito

[![Conference](https://img.shields.io/badge/ECAI-2025-red)](https://ebooks.iospress.nl/doi/10.3233/FAIA251198)
[![Conference](https://img.shields.io/badge/DAMI-2026-blue)](https://link.springer.com/article/10.1007/s10618-026-01282-z)

</div>

# Overview

This repository contains the code to run and reproduce the experiments of the Fed2RC, Fed2RC<sup>+</sup>, and MiniFed2RC algorithms and baselines.

Please cite as:

```bibtex
@article{casella26fed2rcplus,
	title        = {Fast federated time series classification using rocket kernels and closed-form classifiers},
	author       = {Casella, Bruno and Fonio, Samuele and Sciandra, Lorenzo and Gallicchio, Claudio and Aldinucci, Marco and Polato, Mirko and Esposito, Roberto},
	year         = 2026,
	journal      = {Data Mining and Knowledge Discovery},
	volume       = 40,
	number       = 6,
	pages        = 122,
	doi          = {10.1007/s10618-026-01282-z},
	issn         = {1573-756X},
	language     = {en}
}

@inproceedings{casella25fed2rc,
	title = {Fed2RC: Federated Rocket Kernels and Ridge Classifier for Time Series Classification},
	shorttitle = {Fed2RC},
	language = {en},
	booktitle = {ECAI 2025},
	publisher = {IOS Press},
	author = {Casella, Bruno and Fonio, Samuele and Sciandra, Lorenzo and Gallicchio, Claudio and Aldinucci, Marco and Polato, Mirko and Esposito, Roberto},
	year = {2025},
	doi = {10.3233/FAIA251198},
	pages = {3297--3304},
}
```

# Abstract
Time series classification is a pivotal task in modern machine learning, with widespread applications in fields such as healthcare, finance, and cybersecurity. While deep learning methods dominate recent developments, their resource demands and privacy limitations hinder deployment on low-power and decentralized environments. To address these challenges, we introduce Fed2RC, a fully federated and gradient-free approach that integrates the efficiency of Rocket-based feature extraction with the robustness of ridge regression in a privacy-preserving setting. Fed2RC builds upon two key ideas: (i) federated selection and aggregation of high-performing random convolution kernels, and (ii) incremental and communication-efficient updates of ridge classifier parameters using closed-form solutions. Additionally, we propose a novel federated protocol for selecting the global ridge regularization parameter $\lambda$, and show how to improve the communication efficiency by matrix factorization techniques. Extensive experiments on the UCR benchmark demonstrate that Fed2RC achieves state-of-the-art results with a fraction of the computation and communication costs.

# Method
<img width="4634" height="3631" alt="fed2rc+" src="https://github.com/user-attachments/assets/1b8f0204-22f0-4f1d-861d-f31a790cc134" />


## Usage
- Clone this repo.
- Download and unzip the UCRArchive Time Series Classification dataset: [UCRArchive](https://www.cs.ucr.edu/%7Eeamonn/time_series_data_2018/), and place it in the same directory as the repository.
- Install the requirements. 
- Run experiments (Fed2RC and baselines) with the [fluke](https://makgyver.github.io/fluke/first_run.html) framework for FL. If you want to run Fed2RC experiments without Fluke, please see `code/fed2rc_no_fluke.py`.

## Results
The results directory reports the accuracy and F1-score metrics for all datasets of the UCR Archive. Results are reported for both Fed2RC and baselines and expressed in terms of accuracy and F1-score. For Fed2RC, additional results on communication costs are also reported.


## Contributors
* Bruno Casella <bruno.casella@unito.it>  

* Samuele Fonio <samuele.fonio@unito.it>

* Lorenzo Sciandra <lorenzo.sciandra@unito.it>

* Claudio Gallicchio <claudio.gallicchio@unipi.it>

* Marco Aldinucci <marco.aldinucci@unito.it>

* Mirko Polato <mirko.polato@unito.it>

* Roberto Esposito <roberto.esposito@unito.it>
