# Release audit

Original course slides identified AI4I 2020, Random Forest, XGBoost and Isolation Forest and reported near-perfect supervised results. They also listed outcome-indicator features PWF and HDF among the Random Forest importance values. This indicates potential label leakage; the percentages in those slides are not reproduced or claimed here.

The new repository was independently implemented from the public benchmark, using only the six acquisition-side sensor fields and three deterministic sensor-derived fields. It includes the unchanged official CC BY 4.0 dataset with DOI, source and license attribution. No original team code, slides or graphics are redistributed. Training and preprocessing are restricted to train partitions; alert thresholds are selected on validation; test labels are reserved for evaluation. A separate ordered split shows sensitivity to partition choice.

Evaluation uses precision, recall, F1, average precision, ROC-AUC and balanced accuracy instead of relying on accuracy alone. The always-normal baseline and counts show missed failures and false alerts. No claims of operational forecasting, actual industrial use, calibrated probabilities or real-time telemetry.

Fresh full-data results are in the release; dashboard routes and assessment were tested locally. Remote CI, Mac compatibility and public publication have not yet been verified.
