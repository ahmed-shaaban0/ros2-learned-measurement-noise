# Adapting and calibrating

Means over 50 runs of 60 s per condition and five networks.
Written by `scripts/make_figures_adaptive.py` from `adaptive_summary.json`.

## Position error (cm), as measured, no gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix | wrong principal point |
|---|---|---|---|---|---|---|---|
| Learned, fixed calibration | 0.79 | 1.21 | 1.07 | 1.19 | 11.15 | 1.05 | 3.93 |
| Variational scale | 0.78 | 1.21 | 1.04 | 0.94 | 8.51 | 0.99 | 2.51 |
| Window scale, residuals | 0.79 | 1.21 | 1.09 | 1.24 | 8.17 | 1.06 | 2.51 |
| Window scale, innovations | 0.87 | 1.30 | 1.25 | 1.49 | 11.87 | 1.22 | 6.53 |
| Focal scale as a state | 0.87 | 1.31 | 1.25 | 1.31 | 1.20 | 1.17 | 5.21 |
| Focal scale and principal point | 0.94 | 1.42 | 1.33 | 1.40 | 1.31 | 1.27 | 1.28 |

## Coverage of the 95 % ellipse (%), as measured, no gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix | wrong principal point |
|---|---|---|---|---|---|---|---|
| Learned, fixed calibration | 94 | 94 | 79 | 86 | 1 | 88 | 8 |
| Variational scale | 93 | 93 | 80 | 93 | 2 | 89 | 21 |
| Window scale, residuals | 94 | 93 | 79 | 89 | 3 | 88 | 22 |
| Window scale, innovations | 67 | 71 | 55 | 71 | 2 | 67 | 5 |
| Focal scale as a state | 92 | 90 | 75 | 81 | 62 | 84 | 5 |
| Focal scale and principal point | 89 | 86 | 75 | 77 | 57 | 81 | 55 |

## Heading error (mrad), as measured, no gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix | wrong principal point |
|---|---|---|---|---|---|---|---|
| Learned, fixed calibration | 14.9 | 26.8 | 17.3 | 17.1 | 26.4 | 19.2 | 22.0 |
| Variational scale | 14.9 | 26.8 | 17.3 | 16.8 | 23.5 | 19.1 | 19.9 |
| Window scale, residuals | 14.9 | 26.8 | 17.4 | 17.3 | 23.2 | 19.2 | 20.0 |
| Window scale, innovations | 15.0 | 26.9 | 17.6 | 18.6 | 32.8 | 19.8 | 31.1 |
| Focal scale as a state | 14.9 | 26.9 | 17.4 | 17.1 | 15.5 | 19.2 | 22.2 |
| Focal scale and principal point | 15.0 | 26.9 | 17.5 | 17.2 | 15.6 | 19.3 | 15.5 |

## Worst error of a run (cm), as measured, no gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix | wrong principal point |
|---|---|---|---|---|---|---|---|
| Learned, fixed calibration | 6.4 | 6.5 | 6.7 | 7.6 | 20.0 | 6.8 | 10.0 |
| Variational scale | 6.3 | 6.5 | 6.2 | 6.4 | 15.0 | 6.2 | 8.1 |
| Window scale, residuals | 6.4 | 6.5 | 6.7 | 7.5 | 15.8 | 6.6 | 8.7 |
| Window scale, innovations | 6.4 | 6.6 | 7.0 | 8.8 | 25.3 | 7.6 | 17.1 |
| Focal scale as a state | 6.5 | 6.6 | 6.9 | 7.8 | 7.0 | 6.9 | 12.7 |
| Focal scale and principal point | 6.6 | 6.7 | 7.0 | 7.9 | 7.1 | 7.1 | 6.7 |

## Normalised estimation error squared (ideal 3), as measured, no gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix | wrong principal point |
|---|---|---|---|---|---|---|---|
| Learned, fixed calibration | 2.79 | 2.74 | 5.17 | 11.7 | 8e+03 | 5.86 | 1.18e+04 |
| Variational scale | 2.87 | 2.83 | 4.86 | 3.05 | 441 | 3.6 | 839 |
| Window scale, residuals | 2.86 | 2.84 | 5.22 | 12.5 | 416 | 5.15 | 691 |
| Window scale, innovations | 8.94 | 8.2 | 15.5 | 52.5 | 5.11e+04 | 40.6 | 1.06e+05 |
| Focal scale as a state | 3.06 | 3.33 | 5.56 | 13.1 | 10.7 | 6.45 | 1.05e+04 |
| Focal scale and principal point | 3.78 | 4.04 | 5.71 | 13.9 | 13.3 | 7.22 | 16.9 |

## Likelihood loss of the true position, as measured, no gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix | wrong principal point |
|---|---|---|---|---|---|---|---|
| Learned, fixed calibration | -9.21 | -8.63 | -7.37 | -4.39 | 3247.53 | -7.31 | 269.69 |
| Variational scale | -9.20 | -8.61 | -7.43 | -8.44 | 186.76 | -8.36 | 37.51 |
| Window scale, residuals | -9.18 | -8.62 | -7.24 | -3.76 | 175.87 | -7.57 | 35.20 |
| Window scale, innovations | -7.50 | -7.00 | -4.55 | 11.51 | 19445.31 | 4.03 | 1477.00 |
| Focal scale as a state | -8.82 | -8.06 | -6.90 | -3.60 | -5.11 | -6.76 | 328.17 |
| Focal scale and principal point | -8.42 | -7.60 | -6.74 | -3.28 | -4.12 | -6.36 | -2.63 |

## Position error (cm), as measured, with gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix | wrong principal point |
|---|---|---|---|---|---|---|---|
| Learned, fixed calibration | 0.78 | 1.21 | 1.02 | 0.91 | 7.64 | 0.96 | 2.66 |
| Variational scale | 0.78 | 1.21 | 1.02 | 0.90 | 6.83 | 0.96 | 2.70 |
| Window scale, residuals | 0.78 | 1.21 | 1.02 | 0.90 | 6.83 | 0.96 | 2.56 |
| Window scale, innovations | 0.91 | 1.34 | 1.16 | 1.08 | 6.80 | 1.08 | 2.68 |
| Focal scale as a state | 0.86 | 1.30 | 1.18 | 1.01 | 1.24 | 1.07 | 3.73 |
| Focal scale and principal point | 0.94 | 1.42 | 1.25 | 1.09 | 1.36 | 1.16 | 1.27 |

## Coverage of the 95 % ellipse (%), as measured, with gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix | wrong principal point |
|---|---|---|---|---|---|---|---|
| Learned, fixed calibration | 94 | 94 | 82 | 95 | 6 | 91 | 13 |
| Variational scale | 94 | 94 | 82 | 95 | 9 | 91 | 15 |
| Window scale, residuals | 94 | 94 | 81 | 95 | 10 | 91 | 18 |
| Window scale, innovations | 67 | 70 | 62 | 70 | 8 | 68 | 13 |
| Focal scale as a state | 92 | 90 | 79 | 94 | 71 | 88 | 11 |
| Focal scale and principal point | 89 | 86 | 78 | 91 | 66 | 85 | 57 |

## Heading error (mrad), as measured, with gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix | wrong principal point |
|---|---|---|---|---|---|---|---|
| Learned, fixed calibration | 15.4 | 26.9 | 17.5 | 17.6 | 37.4 | 19.6 | 20.7 |
| Variational scale | 15.4 | 26.9 | 17.5 | 17.5 | 29.7 | 19.6 | 20.1 |
| Window scale, residuals | 15.4 | 26.9 | 17.5 | 17.5 | 29.4 | 19.6 | 20.1 |
| Window scale, innovations | 16.5 | 27.6 | 18.0 | 19.0 | 30.0 | 20.7 | 22.7 |
| Focal scale as a state | 15.4 | 26.9 | 17.5 | 17.6 | 16.4 | 19.6 | 22.9 |
| Focal scale and principal point | 15.5 | 26.9 | 17.6 | 17.6 | 16.6 | 19.6 | 16.1 |

## Worst error of a run (cm), as measured, with gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix | wrong principal point |
|---|---|---|---|---|---|---|---|
| Learned, fixed calibration | 6.3 | 6.5 | 6.2 | 6.4 | 15.5 | 6.2 | 7.8 |
| Variational scale | 6.3 | 6.5 | 6.2 | 6.4 | 14.3 | 6.1 | 7.8 |
| Window scale, residuals | 6.3 | 6.5 | 6.2 | 6.4 | 14.4 | 6.2 | 7.8 |
| Window scale, innovations | 6.4 | 6.6 | 6.4 | 6.5 | 14.5 | 6.3 | 8.1 |
| Focal scale as a state | 6.4 | 6.6 | 6.5 | 6.4 | 7.3 | 6.3 | 9.7 |
| Focal scale and principal point | 6.5 | 6.7 | 6.4 | 6.5 | 7.5 | 6.4 | 6.7 |

## Normalised estimation error squared (ideal 3), as measured, with gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix | wrong principal point |
|---|---|---|---|---|---|---|---|
| Learned, fixed calibration | 2.76 | 2.7 | 4.54 | 2.74 | 3.09e+03 | 3.24 | 9.16e+03 |
| Variational scale | 2.78 | 2.74 | 4.53 | 2.62 | 2.9e+03 | 3.2 | 3.64e+03 |
| Window scale, residuals | 2.79 | 2.75 | 4.62 | 2.6 | 2.01e+03 | 3.22 | 2.13e+03 |
| Window scale, innovations | 8.69 | 8.31 | 11.6 | 8.06 | 2.15e+04 | 8.9 | 6.43e+04 |
| Focal scale as a state | 3.05 | 3.28 | 4.96 | 2.95 | 6.99 | 3.59 | 6.62e+03 |
| Focal scale and principal point | 3.76 | 4.01 | 5.16 | 3.4 | 10.7 | 4.05 | 15.5 |

## Likelihood loss of the true position, as measured, with gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix | wrong principal point |
|---|---|---|---|---|---|---|---|
| Learned, fixed calibration | -9.22 | -8.64 | -7.60 | -8.62 | 606.37 | -8.53 | 97.93 |
| Variational scale | -9.25 | -8.67 | -7.58 | -8.68 | 543.53 | -8.57 | 68.20 |
| Window scale, residuals | -9.23 | -8.67 | -7.53 | -8.66 | 402.25 | -8.54 | 50.68 |
| Window scale, innovations | -7.29 | -6.67 | -5.81 | -6.90 | 2585.25 | -6.81 | 177.41 |
| Focal scale as a state | -8.82 | -8.07 | -7.14 | -8.28 | -6.73 | -8.09 | 104.34 |
| Focal scale and principal point | -8.43 | -7.62 | -6.93 | -7.99 | -5.29 | -7.76 | -3.23 |

## Position error (cm), range bias removed, no gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix | wrong principal point |
|---|---|---|---|---|---|---|---|
| Learned, fixed calibration | 0.75 | 1.17 | 0.96 | 1.13 | 11.02 | 1.00 | 3.35 |
| Variational scale | 0.74 | 1.17 | 0.94 | 0.91 | 7.75 | 0.92 | 2.52 |
| Window scale, residuals | 0.75 | 1.17 | 0.97 | 1.20 | 9.14 | 1.02 | 2.56 |
| Window scale, innovations | 0.80 | 1.23 | 1.11 | 1.36 | 12.12 | 1.19 | 6.44 |
| Focal scale as a state | 0.81 | 1.23 | 1.12 | 1.22 | 1.04 | 1.10 | 4.82 |
| Focal scale and principal point | 0.84 | 1.28 | 1.19 | 1.29 | 1.15 | 1.14 | 1.12 |

## Coverage of the 95 % ellipse (%), range bias removed, no gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix | wrong principal point |
|---|---|---|---|---|---|---|---|
| Learned, fixed calibration | 94 | 95 | 88 | 85 | 1 | 90 | 7 |
| Variational scale | 92 | 92 | 89 | 94 | 9 | 91 | 14 |
| Window scale, residuals | 93 | 93 | 88 | 89 | 3 | 90 | 14 |
| Window scale, innovations | 67 | 72 | 62 | 71 | 1 | 68 | 4 |
| Focal scale as a state | 93 | 93 | 87 | 83 | 66 | 89 | 4 |
| Focal scale and principal point | 93 | 92 | 87 | 81 | 64 | 89 | 65 |

## Heading error (mrad), range bias removed, no gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix | wrong principal point |
|---|---|---|---|---|---|---|---|
| Learned, fixed calibration | 14.9 | 26.8 | 17.3 | 17.0 | 25.2 | 19.1 | 19.7 |
| Variational scale | 14.9 | 26.8 | 17.3 | 16.9 | 24.2 | 19.1 | 19.1 |
| Window scale, residuals | 14.9 | 26.8 | 17.3 | 17.3 | 24.0 | 19.2 | 19.1 |
| Window scale, innovations | 15.0 | 26.9 | 17.5 | 17.8 | 32.9 | 19.7 | 30.7 |
| Focal scale as a state | 14.9 | 26.9 | 17.3 | 17.0 | 15.4 | 19.2 | 20.2 |
| Focal scale and principal point | 14.9 | 26.9 | 17.4 | 17.1 | 15.4 | 19.2 | 15.3 |

## Worst error of a run (cm), range bias removed, no gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix | wrong principal point |
|---|---|---|---|---|---|---|---|
| Learned, fixed calibration | 6.4 | 6.5 | 6.5 | 7.5 | 20.0 | 6.7 | 8.9 |
| Variational scale | 6.3 | 6.5 | 6.3 | 6.5 | 15.0 | 6.2 | 7.5 |
| Window scale, residuals | 6.4 | 6.5 | 6.5 | 7.5 | 16.2 | 6.6 | 8.0 |
| Window scale, innovations | 6.4 | 6.5 | 6.8 | 8.5 | 25.3 | 7.7 | 16.4 |
| Focal scale as a state | 6.5 | 6.5 | 6.8 | 7.6 | 6.8 | 6.8 | 11.9 |
| Focal scale and principal point | 6.5 | 6.6 | 6.9 | 8.0 | 7.1 | 6.8 | 6.8 |

## Normalised estimation error squared (ideal 3), range bias removed, no gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix | wrong principal point |
|---|---|---|---|---|---|---|---|
| Learned, fixed calibration | 2.71 | 2.64 | 3.9 | 9.21 | 8.31e+03 | 5 | 1.2e+04 |
| Variational scale | 3.08 | 2.99 | 3.77 | 2.82 | 300 | 3.27 | 509 |
| Window scale, residuals | 2.94 | 2.85 | 3.86 | 10.7 | 438 | 4.68 | 686 |
| Window scale, innovations | 9.15 | 8.31 | 14 | 50.4 | 5.19e+04 | 41.8 | 1.08e+05 |
| Focal scale as a state | 2.82 | 2.91 | 3.94 | 9.43 | 9.54 | 5.15 | 1.08e+04 |
| Focal scale and principal point | 2.95 | 3.02 | 3.98 | 9.97 | 10.9 | 5.21 | 11.6 |

## Likelihood loss of the true position, range bias removed, no gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix | wrong principal point |
|---|---|---|---|---|---|---|---|
| Learned, fixed calibration | -9.41 | -8.82 | -8.07 | -5.79 | 3379.44 | -7.87 | 250.78 |
| Variational scale | -9.38 | -8.77 | -8.11 | -8.67 | 123.74 | -8.73 | 44.15 |
| Window scale, residuals | -9.33 | -8.78 | -8.03 | -4.71 | 187.97 | -7.95 | 46.15 |
| Window scale, innovations | -7.60 | -7.11 | -5.47 | 10.98 | 19691.67 | 3.63 | 1473.39 |
| Focal scale as a state | -9.11 | -8.43 | -7.77 | -5.48 | -5.86 | -7.54 | 320.32 |
| Focal scale and principal point | -8.98 | -8.26 | -7.65 | -5.24 | -5.36 | -7.42 | -5.14 |

## Position error (cm), range bias removed, with gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix | wrong principal point |
|---|---|---|---|---|---|---|---|
| Learned, fixed calibration | 0.74 | 1.17 | 0.94 | 0.87 | 9.43 | 0.91 | 2.84 |
| Variational scale | 0.75 | 1.18 | 0.95 | 0.87 | 7.03 | 0.92 | 2.58 |
| Window scale, residuals | 0.75 | 1.18 | 0.96 | 0.89 | 8.06 | 0.92 | 2.62 |
| Window scale, innovations | 0.84 | 1.31 | 1.09 | 0.98 | 7.75 | 1.02 | 2.89 |
| Focal scale as a state | 0.81 | 1.23 | 1.08 | 0.95 | 1.10 | 0.99 | 3.94 |
| Focal scale and principal point | 0.83 | 1.28 | 1.14 | 0.99 | 1.19 | 1.03 | 1.11 |

## Coverage of the 95 % ellipse (%), range bias removed, with gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix | wrong principal point |
|---|---|---|---|---|---|---|---|
| Learned, fixed calibration | 95 | 95 | 90 | 95 | 11 | 93 | 8 |
| Variational scale | 91 | 92 | 87 | 94 | 14 | 90 | 14 |
| Window scale, residuals | 91 | 92 | 85 | 93 | 8 | 89 | 13 |
| Window scale, innovations | 69 | 74 | 66 | 73 | 10 | 70 | 11 |
| Focal scale as a state | 93 | 93 | 89 | 95 | 79 | 92 | 7 |
| Focal scale and principal point | 93 | 93 | 89 | 94 | 76 | 92 | 69 |

## Heading error (mrad), range bias removed, with gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix | wrong principal point |
|---|---|---|---|---|---|---|---|
| Learned, fixed calibration | 15.4 | 26.9 | 17.5 | 17.7 | 56.8 | 19.6 | 20.5 |
| Variational scale | 15.6 | 27.1 | 17.7 | 17.9 | 30.4 | 19.8 | 19.3 |
| Window scale, residuals | 15.5 | 27.0 | 17.8 | 17.9 | 37.0 | 19.7 | 19.4 |
| Window scale, innovations | 18.1 | 28.7 | 18.8 | 20.9 | 40.0 | 22.0 | 25.9 |
| Focal scale as a state | 15.4 | 26.9 | 17.5 | 17.7 | 16.5 | 19.6 | 24.0 |
| Focal scale and principal point | 15.4 | 26.9 | 17.5 | 17.7 | 16.6 | 19.6 | 16.3 |

## Worst error of a run (cm), range bias removed, with gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix | wrong principal point |
|---|---|---|---|---|---|---|---|
| Learned, fixed calibration | 6.3 | 6.5 | 6.3 | 6.5 | 20.9 | 6.2 | 7.9 |
| Variational scale | 6.3 | 6.5 | 6.2 | 6.5 | 14.8 | 6.2 | 7.6 |
| Window scale, residuals | 6.4 | 6.5 | 6.3 | 6.6 | 16.2 | 6.2 | 7.8 |
| Window scale, innovations | 6.4 | 6.7 | 6.4 | 6.6 | 16.7 | 6.2 | 8.2 |
| Focal scale as a state | 6.4 | 6.5 | 6.5 | 6.5 | 7.1 | 6.3 | 9.8 |
| Focal scale and principal point | 6.4 | 6.6 | 6.6 | 6.5 | 7.3 | 6.3 | 6.8 |

## Normalised estimation error squared (ideal 3), range bias removed, with gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix | wrong principal point |
|---|---|---|---|---|---|---|---|
| Learned, fixed calibration | 2.67 | 2.62 | 3.57 | 2.67 | 2.34e+03 | 2.94 | 8.43e+03 |
| Variational scale | 3.19 | 3.06 | 3.98 | 2.9 | 1.73e+03 | 3.43 | 919 |
| Window scale, residuals | 3.22 | 3.07 | 4.24 | 2.92 | 1.11e+03 | 3.52 | 1.17e+03 |
| Window scale, innovations | 8.07 | 7.39 | 10.1 | 7.41 | 1.77e+04 | 8.24 | 5.19e+04 |
| Focal scale as a state | 2.81 | 2.89 | 3.58 | 2.72 | 6.1 | 3.02 | 5.86e+03 |
| Focal scale and principal point | 2.93 | 3.01 | 3.55 | 2.79 | 7.45 | 3.11 | 9.61 |

## Likelihood loss of the true position, range bias removed, with gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix | wrong principal point |
|---|---|---|---|---|---|---|---|
| Learned, fixed calibration | -9.42 | -8.82 | -8.14 | -8.83 | 633.31 | -8.81 | 110.62 |
| Variational scale | -9.34 | -8.75 | -8.00 | -8.81 | 334.90 | -8.70 | 46.88 |
| Window scale, residuals | -9.29 | -8.72 | -7.87 | -8.76 | 329.07 | -8.63 | 52.53 |
| Window scale, innovations | -7.64 | -7.22 | -6.30 | -7.29 | 2599.96 | -7.14 | 154.30 |
| Focal scale as a state | -9.11 | -8.44 | -7.87 | -8.58 | -7.28 | -8.51 | 117.36 |
| Focal scale and principal point | -8.98 | -8.27 | -7.77 | -8.45 | -6.71 | -8.37 | -6.01 |
