# Robustness benchmark: multi-seed, multi-dataset, bootstrap intervals

- datasets: eurosat,fashion
- splits per class: (800, 100, 120)
- seeds: [27, 28, 29]
- epochs: 12
- bootstrap resamples: 2000
- torch: 2.15.0+cpu
- input size: 32

`Lost` is the share of clean-correct predictions that turn wrong under the listed condition. Intervals are percentile bootstrap over test images (2.5th-97.5th), pairing each stressed prediction with its clean counterpart. `±` is the spread of accuracy across training seeds, not across images.

## eurosat

| Model | Condition | Accuracy (mean ± sd over seeds) | Accuracy 95% CI | Lost | Lost 95% CI | ECE |
| --- | --- | --- | --- | --- | --- | --- |
| Standard | clean | 0.815 ± 0.015 | [0.802, 0.827] | 0.0% | [0.0%, 0.0%] | 0.041 |
| Standard | haze 1 | 0.481 ± 0.016 | [0.465, 0.498] | 45.7% | [43.7%, 47.6%] | 0.216 |
| Standard | haze 2 | 0.300 ± 0.021 | [0.285, 0.316] | 66.0% | [64.0%, 67.9%] | 0.419 |
| Standard | haze 3 | 0.177 ± 0.064 | [0.165, 0.190] | 80.1% | [78.2%, 82.0%] | 0.664 |
| Standard | blur 1 | 0.561 ± 0.054 | [0.544, 0.577] | 35.4% | [33.6%, 37.1%] | 0.128 |
| Standard | blur 2 | 0.431 ± 0.053 | [0.414, 0.446] | 50.8% | [48.8%, 52.7%] | 0.245 |
| Standard | blur 3 | 0.369 ± 0.040 | [0.353, 0.385] | 57.7% | [55.7%, 59.7%] | 0.316 |
| Standard | occlusion 1 | 0.769 ± 0.018 | [0.756, 0.783] | 8.3% | [7.3%, 9.3%] | 0.048 |
| Standard | occlusion 2 | 0.531 ± 0.033 | [0.515, 0.547] | 39.0% | [37.1%, 40.9%] | 0.171 |
| Standard | occlusion 3 | 0.355 ± 0.038 | [0.340, 0.371] | 61.6% | [59.7%, 63.6%] | 0.300 |
| Augmented | clean | 0.754 ± 0.010 | [0.740, 0.769] | 0.0% | [0.0%, 0.0%] | 0.043 |
| Augmented | haze 1 | 0.718 ± 0.004 | [0.703, 0.732] | 10.1% | [8.9%, 11.2%] | 0.078 |
| Augmented | haze 2 | 0.706 ± 0.026 | [0.692, 0.721] | 12.2% | [10.9%, 13.5%] | 0.087 |
| Augmented | haze 3 | 0.652 ± 0.041 | [0.636, 0.668] | 19.7% | [18.0%, 21.2%] | 0.117 |
| Augmented | blur 1 | 0.714 ± 0.010 | [0.699, 0.728] | 10.4% | [9.3%, 11.6%] | 0.039 |
| Augmented | blur 2 | 0.673 ± 0.009 | [0.659, 0.688] | 16.5% | [15.1%, 17.9%] | 0.025 |
| Augmented | blur 3 | 0.624 ± 0.010 | [0.608, 0.640] | 22.9% | [21.2%, 24.5%] | 0.034 |
| Augmented | occlusion 1 | 0.674 ± 0.012 | [0.659, 0.689] | 14.4% | [13.0%, 15.8%] | 0.038 |
| Augmented | occlusion 2 | 0.480 ± 0.021 | [0.464, 0.496] | 41.8% | [39.8%, 43.8%] | 0.170 |
| Augmented | occlusion 3 | 0.434 ± 0.006 | [0.420, 0.451] | 49.1% | [47.0%, 51.1%] | 0.140 |

## fashion

| Model | Condition | Accuracy (mean ± sd over seeds) | Accuracy 95% CI | Lost | Lost 95% CI | ECE |
| --- | --- | --- | --- | --- | --- | --- |
| Standard | clean | 0.825 ± 0.004 | [0.813, 0.837] | 0.0% | [0.0%, 0.0%] | 0.028 |
| Standard | haze 1 | 0.263 ± 0.021 | [0.249, 0.278] | 71.8% | [69.8%, 73.7%] | 0.335 |
| Standard | haze 2 | 0.146 ± 0.010 | [0.134, 0.157] | 84.1% | [82.3%, 86.1%] | 0.468 |
| Standard | haze 3 | 0.101 ± 0.000 | [0.091, 0.111] | 88.4% | [86.6%, 90.1%] | 0.771 |
| Standard | blur 1 | 0.756 ± 0.008 | [0.742, 0.770] | 12.2% | [11.0%, 13.4%] | 0.043 |
| Standard | blur 2 | 0.567 ± 0.041 | [0.551, 0.583] | 36.4% | [34.6%, 38.3%] | 0.085 |
| Standard | blur 3 | 0.440 ± 0.038 | [0.424, 0.456] | 51.6% | [49.6%, 53.7%] | 0.179 |
| Standard | occlusion 1 | 0.818 ± 0.006 | [0.806, 0.831] | 2.4% | [1.9%, 3.0%] | 0.033 |
| Standard | occlusion 2 | 0.774 ± 0.010 | [0.761, 0.788] | 10.0% | [8.9%, 11.1%] | 0.028 |
| Standard | occlusion 3 | 0.434 ± 0.031 | [0.417, 0.448] | 52.3% | [50.5%, 54.3%] | 0.233 |
| Augmented | clean | 0.802 ± 0.007 | [0.789, 0.815] | 0.0% | [0.0%, 0.0%] | 0.027 |
| Augmented | haze 1 | 0.798 ± 0.006 | [0.785, 0.811] | 2.5% | [1.9%, 3.1%] | 0.054 |
| Augmented | haze 2 | 0.790 ± 0.004 | [0.777, 0.803] | 4.7% | [4.0%, 5.6%] | 0.081 |
| Augmented | haze 3 | 0.758 ± 0.010 | [0.744, 0.771] | 9.7% | [8.7%, 10.8%] | 0.117 |
| Augmented | blur 1 | 0.801 ± 0.010 | [0.787, 0.813] | 5.2% | [4.4%, 6.1%] | 0.046 |
| Augmented | blur 2 | 0.772 ± 0.005 | [0.758, 0.785] | 10.0% | [9.0%, 11.2%] | 0.052 |
| Augmented | blur 3 | 0.749 ± 0.004 | [0.734, 0.763] | 13.6% | [12.3%, 14.8%] | 0.068 |
| Augmented | occlusion 1 | 0.798 ± 0.002 | [0.785, 0.811] | 2.9% | [2.3%, 3.5%] | 0.029 |
| Augmented | occlusion 2 | 0.766 ± 0.015 | [0.753, 0.779] | 9.3% | [8.2%, 10.4%] | 0.052 |
| Augmented | occlusion 3 | 0.504 ± 0.008 | [0.488, 0.520] | 42.7% | [40.8%, 44.5%] | 0.129 |
