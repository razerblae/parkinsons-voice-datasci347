# Data sources

The two CSV files are the original, unmodified tabular downloads from the UCI Machine Learning Repository. Both are distributed under the [Creative Commons Attribution 4.0 International license](https://creativecommons.org/licenses/by/4.0/).

| File | Attribution | SHA-256 |
| --- | --- | --- |
| `parkinsons.data` | Little, M. (2007). *Parkinsons*. UCI Machine Learning Repository. [Dataset DOI](https://doi.org/10.24432/C59C74) | `a36116c2deac07895b79ce97a2f99a1b3720ac4892995ff5c3b9ccb397ed2bc5` |
| `telemonitoring/parkinsons_updrs.data` | Tsanas, A., & Little, M. (2009). *Parkinsons Telemonitoring*. UCI Machine Learning Repository. [Dataset DOI](https://doi.org/10.24432/C5ZS3N) | `f2c7d5025dec4e92e7feae367a5f7ccf58789a10ac6b54bdf15976c599f9dd39` |

The detection CSV has 195 rows and 32 distinct speaker IDs after removing the final recording suffix from `name`. The UCI narrative lists 31 people, including 23 with Parkinson’s. Its summary box lists 197 instances. The analysis uses all 195 supplied rows and groups them by the 32 IDs in the CSV. [UCI detection data description](https://archive.ics.uci.edu/dataset/174/parkinsons)

The telemonitoring CSV contains interpolated motor and total Unified Parkinson’s Disease Rating Scale (UPDRS) scores for recordings from people with Parkinson’s. The published data description defines the two targets and the acoustic features. [UCI telemonitoring data description](https://archive.ics.uci.edu/dataset/189/parkinsons+telemonitoring)
