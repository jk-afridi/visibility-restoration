# Evaluation results

Mean scores over all test images. Higher PSNR and SSIM are better.

## Low-light enhancement (15 images)

| Method | PSNR (dB) | SSIM | Time per image (s) |
| --- | --- | --- | --- |
| Histogram eq. | 14.24 | 0.449 | 0.00 |
| CLAHE | 9.13 | 0.390 | 0.01 |
| Gamma 0.4 | 14.53 | 0.708 | 0.00 |
| LIME (ours) | **15.10** | **0.709** | 2.33 |
| DUAL (ours) | 12.45 | 0.602 | 4.02 |
