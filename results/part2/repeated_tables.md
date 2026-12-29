# Repeated errors

Means over 50 runs of 60 s per condition and five networks.
Written by `scripts/make_figures_repeats.py` from `repeated_summary.json`.

## Position error (cm), as measured, no gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix |
|---|---|---|---|---|---|---|
| Fixed noise, likelihood fit | 0.91 | 1.38 | 1.17 | 1.18 | 12.07 | 1.16 |
| Learned, independent | 0.79 | 1.21 | 1.07 | 1.19 | 11.15 | 1.05 |
| Learned, scaled | 0.77 | 1.20 | 1.03 | 1.11 | 11.05 | 1.03 |
| (a) kept error estimated | 0.76 | 1.18 | 1.02 | 1.22 | 10.96 | 1.05 |
| (b) kept error considered | 0.77 | 1.20 | 1.03 | 1.17 | 11.27 | 1.03 |
| (c) noise raised by count | 0.81 | 1.23 | 1.05 | 1.15 | 11.03 | 1.04 |
| (d) spaced sightings | 0.79 | 1.21 | 1.08 | 1.20 | 11.00 | 1.06 |
| (e) covariance intersection | 1.17 | 1.45 | 3.66 | 4.51 | 11.07 | 3.45 |
| Control: random signs | 0.74 | 1.17 | 0.94 | 1.10 | 11.95 | 0.98 |

## Coverage of the 95 % ellipse (%), as measured, no gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix |
|---|---|---|---|---|---|---|
| Fixed noise, likelihood fit | 94 | 92 | 74 | 86 | 1 | 85 |
| Learned, independent | 94 | 94 | 79 | 86 | 1 | 88 |
| Learned, scaled | 97 | 96 | 86 | 90 | 1 | 92 |
| (a) kept error estimated | 97 | 96 | 89 | 82 | 1 | 91 |
| (b) kept error considered | 98 | 97 | 93 | 89 | 1 | 94 |
| (c) noise raised by count | 98 | 98 | 97 | 93 | 1 | 97 |
| (d) spaced sightings | 94 | 94 | 79 | 87 | 1 | 88 |
| (e) covariance intersection | 99 | 99 | 98 | 97 | 1 | 98 |
| Control: random signs | 97 | 97 | 94 | 89 | 2 | 94 |

## Heading error (mrad), as measured, no gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix |
|---|---|---|---|---|---|---|
| Fixed noise, likelihood fit | 15.0 | 27.0 | 17.4 | 17.0 | 31.4 | 19.3 |
| Learned, independent | 14.9 | 26.8 | 17.3 | 17.1 | 26.4 | 19.2 |
| Learned, scaled | 14.9 | 26.9 | 17.3 | 17.0 | 26.4 | 19.2 |
| (a) kept error estimated | 14.9 | 26.9 | 17.3 | 17.0 | 27.0 | 19.2 |
| (b) kept error considered | 14.9 | 26.9 | 17.4 | 17.1 | 27.3 | 19.2 |
| (c) noise raised by count | 15.0 | 26.9 | 17.4 | 17.1 | 26.6 | 19.2 |
| (d) spaced sightings | 15.2 | 26.8 | 17.5 | 17.3 | 25.7 | 19.4 |
| (e) covariance intersection | 15.4 | 27.1 | 22.6 | 24.5 | 24.3 | 24.4 |
| Control: random signs | 14.9 | 26.8 | 17.2 | 17.0 | 37.5 | 19.1 |

## Worst error of a run (cm), as measured, no gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix |
|---|---|---|---|---|---|---|
| Fixed noise, likelihood fit | 6.9 | 7.1 | 7.2 | 7.6 | 20.7 | 7.0 |
| Learned, independent | 6.4 | 6.5 | 6.7 | 7.6 | 20.0 | 6.8 |
| Learned, scaled | 6.2 | 6.4 | 6.5 | 7.1 | 19.5 | 6.5 |
| (a) kept error estimated | 6.4 | 6.5 | 6.8 | 7.9 | 19.7 | 7.0 |
| (b) kept error considered | 6.3 | 6.5 | 6.8 | 7.5 | 20.2 | 6.7 |
| (c) noise raised by count | 6.4 | 6.4 | 6.6 | 7.1 | 19.3 | 6.5 |
| (d) spaced sightings | 6.3 | 6.5 | 6.6 | 7.6 | 19.8 | 6.7 |
| (e) covariance intersection | 8.0 | 7.4 | 28.3 | 51.8 | 23.1 | 34.2 |
| Control: random signs | 6.3 | 6.5 | 6.4 | 7.4 | 42.2 | 6.7 |

## Normalised estimation error squared (ideal 3), as measured, no gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix |
|---|---|---|---|---|---|---|
| Fixed noise, likelihood fit | 2.9 | 2.81 | 6.34 | 5.09 | 2.22e+03 | 4.53 |
| Learned, independent | 2.79 | 2.74 | 5.17 | 11.7 | 8e+03 | 5.86 |
| Learned, scaled | 2.33 | 2.36 | 3.88 | 7.8 | 5.74e+03 | 4.23 |
| (a) kept error estimated | 2.39 | 2.31 | 3.9 | 9.12 | 8.24e+03 | 4.66 |
| (b) kept error considered | 2.15 | 2.14 | 3.51 | 9.07 | 7.86e+03 | 4.15 |
| (c) noise raised by count | 1.82 | 1.92 | 2.27 | 5.99 | 2.56e+03 | 2.78 |
| (d) spaced sightings | 2.75 | 2.74 | 5.17 | 11.7 | 7.95e+03 | 5.79 |
| (e) covariance intersection | 1.32 | 1.46 | 236 | 422 | 2.83e+03 | 840 |
| Control: random signs | 2.27 | 2.22 | 3.1 | 9.71 | 7.91e+03 | 4.75 |

## Likelihood loss of the true position, as measured, no gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix |
|---|---|---|---|---|---|---|
| Fixed noise, likelihood fit | -8.60 | -7.95 | -7.02 | -7.47 | 1022.01 | -7.68 |
| Learned, independent | -9.21 | -8.63 | -7.37 | -4.39 | 3247.53 | -7.31 |
| Learned, scaled | -9.24 | -8.65 | -7.75 | -6.06 | 2363.23 | -7.89 |
| (a) kept error estimated | -9.40 | -8.80 | -8.01 | -5.67 | 3343.58 | -7.89 |
| (b) kept error considered | -9.33 | -8.72 | -8.01 | -5.54 | 3177.79 | -7.95 |
| (c) noise raised by count | -8.97 | -8.43 | -7.92 | -6.51 | 1074.13 | -8.10 |
| (d) spaced sightings | -9.19 | -8.63 | -7.34 | -4.38 | 3225.25 | -7.31 |
| (e) covariance intersection | -7.87 | -7.64 | 69.20 | 20.26 | 1080.13 | 246.72 |
| Control: random signs | -9.46 | -8.88 | -8.38 | -5.39 | 2551.02 | -7.84 |

## Position error (cm), as measured, with gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix |
|---|---|---|---|---|---|---|
| Fixed noise, likelihood fit | 0.99 | 1.47 | 1.25 | 1.20 | 7.09 | 1.23 |
| Learned, independent | 0.78 | 1.21 | 1.02 | 0.91 | 7.64 | 0.96 |
| Learned, scaled | 0.77 | 1.20 | 1.00 | 0.89 | 7.56 | 0.95 |
| (a) kept error estimated | 0.75 | 1.19 | 0.98 | 0.89 | 6.07 | 0.94 |
| (b) kept error considered | 0.76 | 1.20 | 0.95 | 0.90 | 7.81 | 0.93 |
| (c) noise raised by count | 0.81 | 1.23 | 1.00 | 0.96 | 6.49 | 0.98 |
| (d) spaced sightings | 0.79 | 1.21 | 1.03 | 0.92 | 7.62 | 0.97 |
| (e) covariance intersection | 1.15 | 1.45 | 2.51 | 1.36 | 10.55 | 1.67 |
| Control: random signs | 0.74 | 1.17 | 0.92 | 0.85 | 7.23 | 0.91 |

## Coverage of the 95 % ellipse (%), as measured, with gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix |
|---|---|---|---|---|---|---|
| Fixed noise, likelihood fit | 94 | 93 | 82 | 91 | 11 | 89 |
| Learned, independent | 94 | 94 | 82 | 95 | 6 | 91 |
| Learned, scaled | 97 | 96 | 88 | 97 | 5 | 94 |
| (a) kept error estimated | 97 | 97 | 91 | 96 | 9 | 95 |
| (b) kept error considered | 98 | 98 | 96 | 97 | 8 | 97 |
| (c) noise raised by count | 98 | 98 | 98 | 98 | 13 | 98 |
| (d) spaced sightings | 95 | 94 | 82 | 95 | 6 | 91 |
| (e) covariance intersection | 99 | 99 | 98 | 100 | 3 | 99 |
| Control: random signs | 97 | 97 | 95 | 97 | 2 | 97 |

## Heading error (mrad), as measured, with gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix |
|---|---|---|---|---|---|---|
| Fixed noise, likelihood fit | 15.8 | 27.2 | 18.1 | 18.1 | 28.9 | 20.2 |
| Learned, independent | 15.4 | 26.9 | 17.5 | 17.6 | 37.4 | 19.6 |
| Learned, scaled | 15.4 | 26.9 | 17.4 | 17.4 | 34.0 | 19.5 |
| (a) kept error estimated | 15.7 | 27.0 | 17.7 | 18.0 | 32.4 | 19.8 |
| (b) kept error considered | 15.4 | 26.9 | 17.5 | 17.6 | 41.0 | 19.6 |
| (c) noise raised by count | 15.4 | 26.9 | 17.5 | 17.5 | 28.6 | 19.6 |
| (d) spaced sightings | 15.7 | 26.9 | 17.7 | 17.7 | 36.9 | 19.7 |
| (e) covariance intersection | 15.8 | 27.2 | 19.7 | 17.8 | 28.8 | 20.5 |
| Control: random signs | 15.4 | 26.9 | 17.5 | 17.5 | 30.9 | 19.5 |

## Worst error of a run (cm), as measured, with gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix |
|---|---|---|---|---|---|---|
| Fixed noise, likelihood fit | 6.7 | 7.4 | 7.3 | 7.3 | 14.5 | 7.0 |
| Learned, independent | 6.3 | 6.5 | 6.2 | 6.4 | 15.5 | 6.2 |
| Learned, scaled | 6.2 | 6.4 | 6.1 | 6.2 | 15.2 | 6.1 |
| (a) kept error estimated | 6.3 | 6.5 | 6.4 | 6.5 | 14.1 | 6.2 |
| (b) kept error considered | 6.3 | 6.5 | 6.2 | 6.4 | 16.5 | 6.1 |
| (c) noise raised by count | 6.3 | 6.4 | 6.2 | 6.4 | 14.2 | 6.2 |
| (d) spaced sightings | 6.3 | 6.5 | 6.2 | 6.4 | 15.5 | 6.1 |
| (e) covariance intersection | 7.5 | 7.3 | 13.1 | 7.9 | 20.8 | 10.4 |
| Control: random signs | 6.2 | 6.5 | 6.2 | 6.3 | 12.8 | 6.2 |

## Normalised estimation error squared (ideal 3), as measured, with gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix |
|---|---|---|---|---|---|---|
| Fixed noise, likelihood fit | 2.87 | 2.81 | 4.96 | 3.98 | 781 | 3.78 |
| Learned, independent | 2.76 | 2.7 | 4.54 | 2.74 | 3.09e+03 | 3.24 |
| Learned, scaled | 2.33 | 2.34 | 3.56 | 2.34 | 2.47e+03 | 2.68 |
| (a) kept error estimated | 2.3 | 2.29 | 3.41 | 2.48 | 3e+03 | 2.71 |
| (b) kept error considered | 2.14 | 2.12 | 2.79 | 2.34 | 2.87e+03 | 2.38 |
| (c) noise raised by count | 1.82 | 1.91 | 2.09 | 2.03 | 1.3e+03 | 1.98 |
| (d) spaced sightings | 2.72 | 2.7 | 4.53 | 2.72 | 3.09e+03 | 3.19 |
| (e) covariance intersection | 1.32 | 1.46 | 1.94 | 1.41 | 2.33e+03 | 1.73 |
| Control: random signs | 2.26 | 2.19 | 2.79 | 2.31 | 1.81e+03 | 2.42 |

## Likelihood loss of the true position, as measured, with gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix |
|---|---|---|---|---|---|---|
| Fixed noise, likelihood fit | -8.56 | -7.90 | -7.49 | -7.77 | 227.26 | -7.89 |
| Learned, independent | -9.22 | -8.64 | -7.60 | -8.62 | 606.37 | -8.53 |
| Learned, scaled | -9.24 | -8.65 | -7.86 | -8.64 | 520.10 | -8.61 |
| (a) kept error estimated | -9.42 | -8.78 | -8.11 | -8.74 | 382.80 | -8.75 |
| (b) kept error considered | -9.33 | -8.72 | -8.24 | -8.67 | 604.86 | -8.76 |
| (c) noise raised by count | -8.97 | -8.44 | -7.99 | -8.42 | 229.71 | -8.48 |
| (d) spaced sightings | -9.20 | -8.64 | -7.57 | -8.60 | 604.23 | -8.52 |
| (e) covariance intersection | -7.87 | -7.64 | -6.40 | -7.28 | 765.11 | -7.31 |
| Control: random signs | -9.46 | -8.89 | -8.45 | -8.83 | 93.52 | -8.92 |

## Position error (cm), range bias removed, no gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix |
|---|---|---|---|---|---|---|
| Fixed noise, likelihood fit | 0.90 | 1.35 | 1.16 | 1.18 | 12.06 | 1.13 |
| Learned, independent | 0.75 | 1.17 | 0.96 | 1.13 | 11.02 | 1.00 |
| Learned, scaled | 0.75 | 1.17 | 0.96 | 1.13 | 11.02 | 1.00 |
| (a) kept error estimated | 0.74 | 1.17 | 0.97 | 1.12 | 10.86 | 1.01 |
| (b) kept error considered | 0.74 | 1.17 | 0.97 | 1.14 | 11.11 | 1.01 |
| (c) noise raised by count | 0.77 | 1.20 | 0.99 | 1.08 | 10.88 | 1.00 |
| (d) spaced sightings | 0.75 | 1.17 | 0.97 | 1.14 | 10.87 | 1.01 |
| (e) covariance intersection | 1.08 | 1.36 | 2.89 | 3.89 | 10.65 | 2.81 |
| Control: random signs | 0.72 | 1.15 | 0.92 | 1.07 | 10.32 | 0.96 |

## Coverage of the 95 % ellipse (%), range bias removed, no gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix |
|---|---|---|---|---|---|---|
| Fixed noise, likelihood fit | 95 | 94 | 74 | 87 | 1 | 87 |
| Learned, independent | 94 | 95 | 88 | 85 | 1 | 90 |
| Learned, scaled | 94 | 95 | 88 | 85 | 1 | 90 |
| (a) kept error estimated | 97 | 96 | 89 | 86 | 1 | 92 |
| (b) kept error considered | 97 | 97 | 92 | 88 | 1 | 93 |
| (c) noise raised by count | 98 | 98 | 98 | 92 | 1 | 96 |
| (d) spaced sightings | 95 | 95 | 88 | 85 | 1 | 91 |
| (e) covariance intersection | 99 | 99 | 96 | 96 | 1 | 98 |
| Control: random signs | 97 | 98 | 92 | 88 | 2 | 94 |

## Heading error (mrad), range bias removed, no gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix |
|---|---|---|---|---|---|---|
| Fixed noise, likelihood fit | 15.0 | 26.9 | 17.4 | 17.0 | 31.2 | 19.3 |
| Learned, independent | 14.9 | 26.8 | 17.3 | 17.0 | 25.2 | 19.1 |
| Learned, scaled | 14.9 | 26.8 | 17.3 | 17.0 | 25.2 | 19.1 |
| (a) kept error estimated | 14.9 | 26.9 | 17.3 | 17.0 | 26.0 | 19.2 |
| (b) kept error considered | 14.9 | 26.8 | 17.3 | 17.0 | 25.8 | 19.2 |
| (c) noise raised by count | 14.9 | 26.9 | 17.3 | 17.0 | 25.5 | 19.2 |
| (d) spaced sightings | 15.2 | 26.8 | 17.5 | 17.2 | 24.3 | 19.3 |
| (e) covariance intersection | 15.3 | 27.1 | 20.8 | 24.6 | 22.1 | 23.4 |
| Control: random signs | 14.9 | 26.8 | 17.2 | 16.9 | 31.9 | 19.1 |

## Worst error of a run (cm), range bias removed, no gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix |
|---|---|---|---|---|---|---|
| Fixed noise, likelihood fit | 7.2 | 7.1 | 7.3 | 7.8 | 20.5 | 7.1 |
| Learned, independent | 6.4 | 6.5 | 6.5 | 7.5 | 20.0 | 6.7 |
| Learned, scaled | 6.4 | 6.5 | 6.5 | 7.5 | 20.0 | 6.7 |
| (a) kept error estimated | 6.4 | 6.5 | 6.6 | 7.7 | 19.6 | 6.8 |
| (b) kept error considered | 6.4 | 6.5 | 6.6 | 7.6 | 20.0 | 6.7 |
| (c) noise raised by count | 6.4 | 6.5 | 6.5 | 7.0 | 19.1 | 6.4 |
| (d) spaced sightings | 6.3 | 6.5 | 6.5 | 7.5 | 19.6 | 6.7 |
| (e) covariance intersection | 8.2 | 7.3 | 21.0 | 47.7 | 20.2 | 28.0 |
| Control: random signs | 6.3 | 6.5 | 6.3 | 7.3 | 35.9 | 6.6 |

## Normalised estimation error squared (ideal 3), range bias removed, no gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix |
|---|---|---|---|---|---|---|
| Fixed noise, likelihood fit | 2.73 | 2.64 | 6.31 | 4.98 | 2.23e+03 | 4.35 |
| Learned, independent | 2.71 | 2.64 | 3.9 | 9.21 | 8.31e+03 | 5 |
| Learned, scaled | 2.71 | 2.64 | 3.9 | 9.21 | 8.31e+03 | 5 |
| (a) kept error estimated | 2.42 | 2.42 | 3.72 | 7.82 | 8.41e+03 | 4.33 |
| (b) kept error considered | 2.3 | 2.26 | 3.36 | 8.17 | 8.17e+03 | 4.29 |
| (c) noise raised by count | 1.89 | 1.94 | 2.14 | 5.08 | 2.34e+03 | 2.74 |
| (d) spaced sightings | 2.67 | 2.64 | 3.88 | 9.22 | 8.25e+03 | 4.96 |
| (e) covariance intersection | 1.4 | 1.5 | 7.49 | 868 | 3.21e+03 | 333 |
| Control: random signs | 2.23 | 2.13 | 3.29 | 8.55 | 7.45e+03 | 4.44 |

## Likelihood loss of the true position, range bias removed, no gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix |
|---|---|---|---|---|---|---|
| Fixed noise, likelihood fit | -8.71 | -8.06 | -7.06 | -7.56 | 1027.25 | -7.79 |
| Learned, independent | -9.41 | -8.82 | -8.07 | -5.79 | 3379.44 | -7.87 |
| Learned, scaled | -9.41 | -8.82 | -8.07 | -5.79 | 3379.44 | -7.87 |
| (a) kept error estimated | -9.43 | -8.80 | -8.07 | -6.36 | 3415.56 | -8.10 |
| (b) kept error considered | -9.39 | -8.80 | -8.14 | -6.12 | 3313.37 | -8.03 |
| (c) noise raised by count | -9.07 | -8.54 | -8.05 | -7.11 | 979.55 | -8.24 |
| (d) spaced sightings | -9.39 | -8.82 | -8.05 | -5.76 | 3351.97 | -7.87 |
| (e) covariance intersection | -8.11 | -7.86 | -5.69 | 20.77 | 1240.67 | 2.36 |
| Control: random signs | -9.64 | -9.06 | -8.37 | -6.12 | 2297.08 | -8.14 |

## Position error (cm), range bias removed, with gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix |
|---|---|---|---|---|---|---|
| Fixed noise, likelihood fit | 0.95 | 1.42 | 1.21 | 1.14 | 8.26 | 1.09 |
| Learned, independent | 0.74 | 1.17 | 0.94 | 0.87 | 9.43 | 0.91 |
| Learned, scaled | 0.74 | 1.17 | 0.94 | 0.87 | 9.43 | 0.91 |
| (a) kept error estimated | 0.73 | 1.18 | 0.95 | 0.87 | 8.32 | 0.91 |
| (b) kept error considered | 0.74 | 1.18 | 0.94 | 0.87 | 9.25 | 0.91 |
| (c) noise raised by count | 0.77 | 1.20 | 0.97 | 0.92 | 8.45 | 0.94 |
| (d) spaced sightings | 0.74 | 1.17 | 0.94 | 0.88 | 9.46 | 0.91 |
| (e) covariance intersection | 1.05 | 1.36 | 2.30 | 1.26 | 10.54 | 1.57 |
| Control: random signs | 0.71 | 1.15 | 0.92 | 0.82 | 9.22 | 0.88 |

## Coverage of the 95 % ellipse (%), range bias removed, with gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix |
|---|---|---|---|---|---|---|
| Fixed noise, likelihood fit | 96 | 95 | 84 | 93 | 5 | 92 |
| Learned, independent | 95 | 95 | 90 | 95 | 11 | 93 |
| Learned, scaled | 95 | 95 | 90 | 95 | 11 | 93 |
| (a) kept error estimated | 97 | 96 | 91 | 96 | 12 | 95 |
| (b) kept error considered | 97 | 97 | 94 | 97 | 12 | 96 |
| (c) noise raised by count | 98 | 98 | 98 | 97 | 11 | 98 |
| (d) spaced sightings | 95 | 95 | 90 | 95 | 11 | 93 |
| (e) covariance intersection | 99 | 99 | 97 | 99 | 4 | 98 |
| Control: random signs | 98 | 98 | 94 | 97 | 5 | 96 |

## Heading error (mrad), range bias removed, with gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix |
|---|---|---|---|---|---|---|
| Fixed noise, likelihood fit | 15.8 | 27.2 | 18.1 | 18.2 | 37.2 | 20.2 |
| Learned, independent | 15.4 | 26.9 | 17.5 | 17.7 | 56.8 | 19.6 |
| Learned, scaled | 15.4 | 26.9 | 17.5 | 17.7 | 56.8 | 19.6 |
| (a) kept error estimated | 15.4 | 26.9 | 17.5 | 17.7 | 51.3 | 19.6 |
| (b) kept error considered | 15.4 | 26.9 | 17.5 | 17.7 | 55.9 | 19.6 |
| (c) noise raised by count | 15.4 | 26.9 | 17.4 | 17.5 | 49.1 | 19.5 |
| (d) spaced sightings | 15.7 | 26.9 | 17.7 | 17.9 | 56.2 | 19.7 |
| (e) covariance intersection | 15.8 | 27.2 | 19.4 | 17.9 | 33.5 | 20.4 |
| Control: random signs | 15.3 | 26.9 | 17.5 | 17.7 | 43.0 | 19.6 |

## Worst error of a run (cm), range bias removed, with gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix |
|---|---|---|---|---|---|---|
| Fixed noise, likelihood fit | 6.8 | 7.4 | 7.4 | 7.4 | 15.9 | 6.7 |
| Learned, independent | 6.3 | 6.5 | 6.3 | 6.5 | 20.9 | 6.2 |
| Learned, scaled | 6.3 | 6.5 | 6.3 | 6.5 | 20.9 | 6.2 |
| (a) kept error estimated | 6.3 | 6.5 | 6.3 | 6.5 | 18.3 | 6.2 |
| (b) kept error considered | 6.3 | 6.5 | 6.3 | 6.5 | 20.6 | 6.2 |
| (c) noise raised by count | 6.3 | 6.5 | 6.3 | 6.5 | 17.9 | 6.2 |
| (d) spaced sightings | 6.3 | 6.5 | 6.3 | 6.5 | 20.8 | 6.1 |
| (e) covariance intersection | 7.6 | 7.3 | 12.3 | 8.1 | 20.7 | 9.9 |
| Control: random signs | 6.3 | 6.5 | 6.2 | 6.4 | 16.7 | 6.2 |

## Normalised estimation error squared (ideal 3), range bias removed, with gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix |
|---|---|---|---|---|---|---|
| Fixed noise, likelihood fit | 2.64 | 2.52 | 4.76 | 3.57 | 865 | 3.27 |
| Learned, independent | 2.67 | 2.62 | 3.57 | 2.67 | 2.34e+03 | 2.94 |
| Learned, scaled | 2.67 | 2.62 | 3.57 | 2.67 | 2.34e+03 | 2.94 |
| (a) kept error estimated | 2.37 | 2.4 | 3.35 | 2.5 | 2.43e+03 | 2.69 |
| (b) kept error considered | 2.27 | 2.24 | 3.02 | 2.39 | 2.21e+03 | 2.53 |
| (c) noise raised by count | 1.87 | 1.94 | 2.07 | 2.11 | 1.01e+03 | 2.03 |
| (d) spaced sightings | 2.66 | 2.62 | 3.55 | 2.68 | 2.34e+03 | 2.91 |
| (e) covariance intersection | 1.39 | 1.49 | 2.71 | 1.51 | 2.35e+03 | 2.36 |
| Control: random signs | 2.18 | 2.1 | 2.98 | 2.24 | 1.24e+03 | 2.45 |

## Likelihood loss of the true position, range bias removed, with gate

| Method | as in training | strong blur | darkness | occlusion | wrong focal length | changing mix |
|---|---|---|---|---|---|---|
| Fixed noise, likelihood fit | -8.70 | -8.07 | -7.61 | -7.96 | 295.84 | -8.17 |
| Learned, independent | -9.42 | -8.82 | -8.14 | -8.83 | 633.31 | -8.81 |
| Learned, scaled | -9.42 | -8.82 | -8.14 | -8.83 | 633.31 | -8.81 |
| (a) kept error estimated | -9.44 | -8.80 | -8.14 | -8.83 | 672.18 | -8.83 |
| (b) kept error considered | -9.40 | -8.80 | -8.22 | -8.82 | 595.75 | -8.82 |
| (c) noise raised by count | -9.07 | -8.54 | -8.07 | -8.54 | 330.47 | -8.58 |
| (d) spaced sightings | -9.39 | -8.82 | -8.12 | -8.80 | 628.10 | -8.80 |
| (e) covariance intersection | -8.12 | -7.86 | -6.45 | -7.57 | 705.18 | -7.51 |
| Control: random signs | -9.66 | -9.07 | -8.43 | -9.04 | 163.28 | -9.05 |
