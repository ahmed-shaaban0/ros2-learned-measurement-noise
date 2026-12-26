# Results

Means over 50 runs of 60 s per condition; the learned model is also averaged over
five training seeds. Written by `scripts/make_figures.py` from `summary.json`.

## Position error (cm)

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix |
|---|---|---|---|---|---|---|
| Odometry only | 52.67 | 52.67 | 52.67 | 52.67 | 52.67 | 52.67 |
| Fixed | 0.91 | 1.37 | 1.21 | 1.21 | 12.22 | 1.18 |
| Fixed with gate | 0.96 | 1.41 | 1.24 | 1.20 | 6.90 | 1.21 |
| Fixed, likelihood fit | 0.91 | 1.38 | 1.17 | 1.18 | 12.07 | 1.16 |
| Analytic | 0.96 | 1.35 | 1.15 | 1.26 | 12.03 | 1.16 |
| Learned | 0.79 | 1.21 | 1.07 | 1.19 | 11.15 | 1.05 |
| Learned with gate | 0.78 | 1.21 | 1.02 | 0.91 | 7.64 | 0.96 |
| Condition statistics | 0.91 | 1.38 | 1.11 | 1.17 | 7.29 | 1.14 |

## Coverage of the 95 % ellipse (%)

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix |
|---|---|---|---|---|---|---|
| Odometry only | 87 | 87 | 87 | 87 | 87 | 87 |
| Fixed | 91 | 90 | 63 | 80 | 1 | 80 |
| Fixed with gate | 92 | 92 | 75 | 88 | 12 | 85 |
| Fixed, likelihood fit | 94 | 92 | 74 | 86 | 1 | 85 |
| Analytic | 86 | 88 | 66 | 78 | 1 | 78 |
| Learned | 94 | 94 | 79 | 86 | 1 | 88 |
| Learned with gate | 94 | 94 | 82 | 95 | 6 | 91 |
| Condition statistics | 94 | 90 | 90 | 94 | 10 | 91 |

## Heading error (mrad)

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix |
|---|---|---|---|---|---|---|
| Odometry only | 397.3 | 397.3 | 397.3 | 397.3 | 397.3 | 397.3 |
| Fixed | 15.0 | 27.0 | 17.5 | 17.1 | 31.7 | 19.3 |
| Fixed with gate | 15.7 | 27.1 | 18.1 | 18.0 | 28.6 | 20.2 |
| Fixed, likelihood fit | 15.0 | 27.0 | 17.4 | 17.0 | 31.4 | 19.3 |
| Analytic | 15.1 | 27.0 | 17.3 | 17.2 | 30.4 | 19.3 |
| Learned | 14.9 | 26.8 | 17.3 | 17.1 | 26.4 | 19.2 |
| Learned with gate | 15.4 | 26.9 | 17.5 | 17.6 | 37.4 | 19.6 |
| Condition statistics | 15.0 | 27.0 | 17.4 | 17.1 | 23.8 | 19.3 |

## Worst error of a run (cm)

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix |
|---|---|---|---|---|---|---|
| Odometry only | 114.3 | 114.3 | 114.3 | 114.3 | 114.3 | 114.3 |
| Fixed | 6.9 | 7.2 | 7.3 | 7.6 | 21.7 | 7.1 |
| Fixed with gate | 6.6 | 7.2 | 7.4 | 7.2 | 14.2 | 6.9 |
| Fixed, likelihood fit | 6.9 | 7.1 | 7.2 | 7.6 | 20.7 | 7.0 |
| Analytic | 7.1 | 7.3 | 7.2 | 7.9 | 21.1 | 7.1 |
| Learned | 6.4 | 6.5 | 6.7 | 7.6 | 20.0 | 6.8 |
| Learned with gate | 6.3 | 6.5 | 6.2 | 6.4 | 15.5 | 6.2 |
| Condition statistics | 6.9 | 7.2 | 6.6 | 7.1 | 11.6 | 6.7 |

## Lost runs (%)

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix |
|---|---|---|---|---|---|---|
| Odometry only | 90 | 90 | 90 | 90 | 90 | 90 |
| Fixed | 0 | 0 | 0 | 0 | 0 | 0 |
| Fixed with gate | 0 | 0 | 0 | 0 | 0 | 0 |
| Fixed, likelihood fit | 0 | 0 | 0 | 0 | 0 | 0 |
| Analytic | 0 | 0 | 0 | 0 | 0 | 0 |
| Learned | 0 | 0 | 0 | 0 | 0 | 0 |
| Learned with gate | 0 | 0 | 0 | 0 | 0 | 0 |
| Condition statistics | 0 | 0 | 0 | 0 | 0 | 0 |

## Normalised estimation error squared (ideal 3)

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix |
|---|---|---|---|---|---|---|
| Odometry only | 4.89 | 4.89 | 4.89 | 4.89 | 4.89 | 4.89 |
| Fixed | 3.78 | 3.28 | 9.67 | 7.78 | 3.4e+03 | 6.52 |
| Fixed with gate | 3.49 | 2.99 | 6.82 | 5.2 | 1.27e+03 | 4.89 |
| Fixed, likelihood fit | 2.9 | 2.81 | 6.34 | 5.09 | 2.22e+03 | 4.53 |
| Analytic | 3.97 | 3.4 | 7.54 | 6.27 | 2.45e+03 | 5.57 |
| Learned | 2.79 | 2.74 | 5.17 | 11.7 | 8e+03 | 5.86 |
| Learned with gate | 2.76 | 2.7 | 4.54 | 2.74 | 3.09e+03 | 3.24 |
| Condition statistics | 2.94 | 3.17 | 3.31 | 2.83 | 39.9 | 3.17 |
