# Evaluation results

Mean scores over all test images. Higher PSNR and SSIM are better.

## Low-light enhancement (5 images)

| Method | PSNR (dB) | SSIM | Time per image (s) |
| --- | --- | --- | --- |
| Histogram eq. | **8.88** | 0.140 | 0.00 |
| CLAHE | 3.73 | 0.345 | 0.02 |
| Gamma 0.4 | 7.84 | 0.736 | 0.00 |
| LIME (ours) | 7.74 | **0.755** | 2.37 |
| DUAL (ours) | 6.10 | 0.646 | 4.14 |

## Haze removal (5 images)

| Method | PSNR (dB) | SSIM | Time per image (s) |
| --- | --- | --- | --- |
| Histogram eq. | 8.91 | 0.640 | 0.00 |
| CLAHE | **19.90** | **0.965** | 0.01 |
| Dark channel (ours) | 8.71 | 0.800 | 0.13 |
