# Visibility restoration

Restores photos taken in bad conditions: **low light** (night, dark rooms) and **haze or fog**. Both methods are classic, published image-processing algorithms implemented in Python, with every intermediate step shown so the result can be explained.

| Problem | Method | Idea in one line |
| --- | --- | --- |
| Low light | LIME (Guo et al., IEEE TIP 2017) | Photo = reflectance × illumination (Retinex). Estimate the illumination map T, then divide: R = L / T. |
| Haze / fog | Dark Channel Prior (He et al., CVPR 2009) | Clear photos have a dark pixel in almost every patch; haze lifts it. That tells us how thick the haze is, so the haze model can be inverted. |

## Quick start

```bash
pip install -r requirements.txt
python -m visrest app                                   # desktop app
python -m visrest lowlight samples/dark_cat.jpg --out output
python -m visrest dehaze   samples/hazy_coffee.jpg --out output
python -m visrest auto     my_photo.jpg --out output     # picks the right method
```

In the app: open a photo (or drag one in, or click a sample), drag the orange line to compare before and after, and move the sliders to see the effect live. **Webcam** restores live video with faster settings. The side panel shows the maps each method computed.

On the command line, each run saves the restored image and a `_steps.jpg` strip: input → intermediate maps → result.

Options: `--gamma 0.4` makes low-light results brighter (default 0.6); `--dual` also fixes over-exposed areas (DUAL method, Zhang et al. 2019).

## How it connects to the DIP course

| Course topic | Where it is used |
| --- | --- |
| Image formation f = i · r (Lecture 4) | LIME's Retinex model L = R · T |
| Min filter / order statistics (Lecture 11) | Dark channel = min filter over each patch |
| Mean (box) filters (Lecture 11) | Guided filter is built from box filters |
| Scaling to a range (Lecture 6) | Displaying the maps |
| Noise (Lectures 10–12) | Brightening amplifies noise, so a denoising step follows |

## Status

- [x] Step 1: both algorithms and a command-line tool
- [x] Step 2: desktop app with before/after slider, live sliders, webcam mode
- [x] Step 3: comparison with histogram equalisation, CLAHE and gamma, PSNR/SSIM scores

## Evaluation

```bash
python -m visrest evaluate --clear my_clear_photos/ --out evaluation      # synthetic dark + hazy versions
python -m visrest evaluate --pairs LOL/eval15/low LOL/eval15/high --out evaluation_lol   # real pairs
```

Writes `results.md` (table), `scores.csv`, `scores.png` (chart) and `grid_*.jpg` (input, every method, true image). The LOL dataset (500 real low/normal-light pairs, Wei et al., BMVC 2018) is available from its project page, https://daooshee.github.io/BMVC2018website/.

Note: the synthetic darkening includes a power curve, which plain gamma correction inverts almost exactly, so synthetic tests favour gamma. Real pairs (LOL) are the fairer low-light test.
- [ ] Step 4: report and gala demo

## References

- X. Guo, Y. Li, H. Ling. LIME: Low-Light Image Enhancement via Illumination Map Estimation. IEEE TIP, 2017.
- K. He, J. Sun, X. Tang. Single Image Haze Removal Using Dark Channel Prior. CVPR 2009 / IEEE TPAMI 2011.
- K. He, J. Sun, X. Tang. Guided Image Filtering. ECCV 2010.
- Q. Zhang, Y. Nie, W.-S. Zheng. Dual Illumination Estimation for Robust Exposure Correction. Computer Graphics Forum, 2019.
- Sample images derived from scikit-image's `coffee` and `chelsea` (CC0), darkened and hazed synthetically.
