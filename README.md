# Level-of-Token Diffusion: a small-scale exploration

![Python](https://img.shields.io/badge/python-3.14-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-MPS-ee4c2c?logo=pytorch&logoColor=white)
[![Paper](https://img.shields.io/badge/arXiv-2610.05816-b31b1b.svg)](https://arxiv.org/abs/2610.05816)
![Status](https://img.shields.io/badge/status-learning%20project-informational)

This repo is my attempt to understand **Level-of-Token Diffusion** (Nakayama et al., 2026) by rebuilding its core idea on a simple M4 Macbook, and then testing the layout side of the idea on different applications such as SFM (structure-from-motion) and driving frames for autonomous driving. Most of this is for learning purposes, and extending the knowledge I learned towards familiar and relevant applications this research can directly help. It does not exactly reproduce the paper's results, and it is not affiliated with the authors.

> [!NOTE]
> All credit for the method goes to the paper's authors. This repo contains none of their code (I could not find a public release when I started) and none of their figures. Links and citations are in [Credits](#credits-and-citation).

## Contents

- [Why I made this](#why-i-made-this)
- [Summary of the paper](#summary-of-the-paper)
- [What I built](#what-i-built)
- [Repository guide](#repository-guide)
- [Results](#results)
- [Applications](#applications)
- [Main takeaways](#main-takeaways)
- [What didn't work, and what I didn't do](#what-didnt-work-and-what-i-didnt-do)
- [What I learned](#what-i-learned)
- [Credits and Citation](#credits-and-citation)

## Why I made this

Research is hard, and while I really haven't gone through the rigorous research process as these authors or many authors did, I tried to replicate in the shortest time frame possible while understanding the findings and learning how to produce and communicate results. This is the first of many of this learning experience, and I hope to not only learn more about the current research space in AI/ML, robotics, and vision but also to understand and apply research practices. Sure, this is a paper that is already very popular and produced, but going through the paper and reproducing it to the best of my ability based on my understanding can help me understand the thoroughness of the research regardless of whether I'm writing the full paper or not.

The paper fine-tunes very large image and video models (FLUX.2 and Wan2.1), which I can't run on my hardware. So I built the idea at toy scale on my MacBook with the elementary MNIST digit dataset, and used the second half of the project to look at where token layouts could come from on real data, whether it's real images or video frames.

## Summary of the paper

Image generators cut a picture into small square pieces called tokens and do the same amount of work on every piece. A blurry background and a face get equal effort.

Level-of-Token Diffusion (LoT) merges neighboring pieces in plain regions into bigger tokens, and keeps small tokens where detail matters. Fewer tokens means less work per generation and/or inference. The arrangement of big and small tokens is called a **layout**, and it can come from boxes, outlines of objects, how busy the texture is, or depth-based blur.

One difficulty is that a big token still has to produce output for every pixel it covers. The authors handle this with a formula they call asymmetric flow, which I implemented (to the best of my ability) and tested against a version without it.

On the large models they fine-tuned, the authors report speedups close to the token reduction. For example, in their video results, using half the tokens gave a 2.26x faster generation. See the paper for the full tables.

## What I built

- A plain image generator (a small diffusion transformer), which is the comparison point.
- A LoT version with mixed-size tokens, plus the paper's recovery formula (LoT Asym) and a version without the formula (LoT Direct).
- Four ways to build layouts: bounding boxes, segmentation masks, texture, and depth-based blur.
- Training, sampling and evaluation code.
- Two applications on real data that use the layout code without any generator: one on structure-from-motion photos, one on driving frames.

**Setup for the training and generation experiments:** handwritten digits (MNIST) on a 32x32 canvas, cut into an 8x8 grid of 64 tokens. The transformer has 4 layers and a width of 128. Models were trained for 10,000 steps. A separate small digit-recognizing network, which gets 98% on real held-out digits, acts as the judge of generated digits.

## Repository guide

| File | What it does |
|---|---|
| `config.py` | All settings in one place |
| `data.py` | Builds the digit canvases |
| `flow.py` | Adds noise, computes the training target, runs the sampler |
| `model.py` | The plain transformer and the LoT transformer |
| `layout.py` | Builds token layouts from boxes, masks, texture or depth blur |
| `tokens.py` | Cuts an image into mixed-size tokens and puts the output back |
| `asym.py` | The paper's squash-and-recover step |
| `train.py` | Training loop for the three models: `baseline`, `lot_direct`, `lot_asym` |
| `metrics.py` | The digit classifier used as judge, and a compute-cost estimate |
| `budget_sweep.py` | Generates at several token budgets and records accuracy and time |
| `sample_grids.py` | Saves grids of generated digits from each model |
| `applications/sfm_layouts.py` | APPLICATION: Layout analysis on structure-from-motion photos |
| `applications/driving_layouts.py` | APPLICATION: Layout analysis on driving frames |

## Results

### Digit generation

Left to right: the plain model, LoT with all tokens, and LoT with 44% of the tokens (28 of 64).

| Baseline (DiT) | LoT, 100% tokens | LoT, 44% tokens |
|---|---|---|
| ![baseline samples](results/figures/samples_baseline_budget1.0.png) | ![LoT full samples](results/figures/samples_lot_asym_budget1.0.png) | ![LoT 44% samples](results/figures/samples_lot_asym_budget0.5.png) |

Baseline Samples: On the baseline model, it reproduces the digits for some of the digits and severely messes up the others. LoT Full Samples (no compression): Similar results with baseline.
\LoT Half Samples (half the tokens): Numbers are written in a more fuzzy/ambiguous manner when generated compared to the above samples with no token compression into the transformer.
\The layouts can only reach certain token counts, so a request for 50% landed on 44%. The numbers below use the counts that were actually reached.

![Accuracy vs Tokens](results/figures/accuracy_vs_budget.png)
*Digit accuracy (as judged by the classifier) against the fraction of tokens kept. Faint dots are individual sampling seeds.*


Accuracy of Models + Given Target Budgets
| Target Budget | Tokens kept | Tokens (of 64) | Baseline  | LoT-direct | LoT-asym |
|---|---|---|---|---|---|
| 100% | 100% | 64 | 0.77 | 0.73 | 0.63 |
| 75% | 81% | 52 | not run | 0.72 | 0.62 |
| 50% | 44% | 28 | not run | 0.58 | 0.52 |
| 25% | 25% | 16 | not run | 0.18 | 0.22 |

The exact numbers are in `results/budget_sweep.csv`.

**Speed.** I timed only the transformer layers, since that is the part LoT shrinks.

![Block Timing](results/figures/block_time_vs_tokens.png)

At 64 tokens a pass took about 7.8 ms, and at 28 tokens about 3.4 ms. That is about 2.3x faster with about 2.3x fewer tokens. Generating a batch of 64 digits end to end took about 0.27 s for the baseline and 1.5 to 1.8 s for my LoT models at full tokens. My LoT code is not the most optimal, so I wouldn't really lean on this metric to evaluate the method.

## Applications

### Structure from motion (SfM)

I took 54 photos of a desk setup and ran COLMAP, which works out where each camera was and finds spots it can recognize across photos. For each photo, I built layouts with the same token count from three cues: texture, COLMAP's matched points, and a random placement as a floor.

![SFM layout example](results/sfm/IMG_1525.png)

*One photo, with the texture layout in the middle and the COLMAP-points layout on the right. Both use the same number of tokens.*

![Overlap vs. Chance](results/sfm/overlap_vs_chance.png)

*Each dot is one photo. Up the y-axis is how much the two layouts pick the same squares for small tokens AKA overlap (0.0 is none, 1.0 is identical). Along the x-axis is what random placement of the square tokens would give. The dashed line (y=x line) is no better than random chance.*

Almost every photo is above the line, so the two cues agree more than chance. Most overlaps were between 0.2 and 0.4, so they also differ in most of the squares they pick.

### Driving frames (CamVid)

For this application, I found a dataset on Kaggle from the University of Cambridge of labeled driving videos. Check the [link]("https://www.kaggle.com/datasets/carlolepelaars/camvid") out to learn more about the dataset. If you would like to download and play around with it, you would need a Kaggle account (it is free 🙂).

CamVid frames come with a label for every pixel (road, sky, car, person, and so on). I chose which classes get small tokens (cars, people, bicycles, etc.) and built layouts from the labels. I compared them with a texture layout and a random layout at the same token count.

![Driving Layouts](results/driving/0001TP_009210.png)

*Left to right: layout from labels, from texture, and random. All three have 463 tokens.*

First 20 frames of the CamVid train split, 19 of which had matching token counts:

| | Value |
|---|---|
| Compression from labels | 2.24x on average (median 2.21x, range 1.75x to 3.04x) |

| Layout | Whole picture (dB) | Cars, people and other fine classes (dB) |
|---|---|---|
| Labels | 21.2 | 26.6 |
| Texture | 24.5 | 25.9 |
| Random | 22.8 | 25.3 |

## Main takeaways

1. **LoT works in miniature.** Going from all tokens to 81% barely changed digit accuracy. At 44% it dropped to around 0.52 to 0.58, and at 25% it was about 0.21.
2. **It did not beat the plain model.** At all tokens my LoT models scored about 0.73 at best against about 0.77 for the baseline DiT.
3. **The transformer part got cheaper in step with the token count.** About 2.3x fewer tokens gave about 2.3x faster layers. Whole-pipeline time in my code was slower than the baseline.
4. **The paper's recovery step made a considerable difference.** With one run each, `lot_asym` and `lot_direct` had considerable differences in accuracy but not much in the sample results. The authors report a large gap on their models, and I did not see it at this scale but my results were at least close enough.
5. **Small digits on a mostly blank canvas never trained well** with this model size and training budget. The main results use a canvas the digit fills, so there is little blank background for LoT to merge.
6. **Photo-based cues and matched-point cues overlap, but are not the same.** Their layouts agreed more than chance and differed in most squares.
7. **Labels gave a small gain where it was targeted, and a cost elsewhere.** On driving frames, label-based layouts kept cars and people slightly closer to the original than texture did (26.6 vs 25.9 dB) and lost more over the whole picture (21.2 vs 24.5 dB).


## What didn't work, and what I didn't do

- **Sparse canvases:** A 64x64 canvas with a small digit, and a 32x32 canvas with a 16-pixel digit, never produced good samples. I tried more training steps, a different noise schedule and a bug fix in my position encoding (a real bug, but it did not fix this). I never found the cause.
- **One trained model per method:** so there are no error bars on the training side.
- **Ablations from the paper that I didn't run:** fitted vs random squashing basis, two token sizes only, and no size signal.
- **Layout controllability test:** moving the fine-token region and checking that the digit follows. My digits fill the canvas, so there was nothing to move.
- **No generation on real photos or driving frames:** The SFM and driving experiments only measure how much detail a layout throws away, using a simple stand-in for token merging (replacing each token's region with its average colour). They don't tell you how a real generator would behave.

## What I learned

- Training loss looked fine for models that generated bad samples. Looking at samples, a one-batch overfit test and a classifier-based score caught what the loss missed.
- The details that matter in a paper are often in the appendix. My first version of several pieces (how the squashing is fitted, the loss, the layout rules) was wrong until I read the appendix.
- Token count and speed are different things. Savings show up in the part of the network that shrinks, and code around it can hide them.
- Chasing a bad result by elimination (sampler, device, position encoding, model size) is slow but works. I found a real bug that way, even though it was not the main problem.

## Credits and Citation

**The method.** Nakayama et al., *Level-of-Token Diffusion*, arXiv:2610.05816, 2026.
[Paper](https://arxiv.org/abs/2610.05816) | [Project page](https://georgenakayama.github.io/lotdiffusion/)

BibTex:
```
@ARTICLE{Nakayama2026-nn,
  title         = "Level-of-Token Diffusion",
  author        = "Nakayama, Kiyohiro and Chao, Brian and Ackermann, Jan and
                   Chen, Hansheng and Tombari, Federico and Guibas, Leonidas and
                   Yariv, Lior and Wetzstein, Gordon",
  journal       = "arXiv [cs.CV]",
  abstract      = "Image and video diffusion models allocate equal computation
                   to every region, even when the intended scene calls for
                   varying levels of detail. The spatial distribution of detail
                   can often be anticipated before generation, indicating where
                   computation can be reduced. We introduce Level-of-Token (LoT)
                   Diffusion, a framework that turns this knowledge into an
                   explicit multiresolution token layout (Level-of-Token layout)
                   for adaptive and efficient generation. Tokens represent
                   rectangular patches of varying sizes and shapes, allocating
                   finer tokens where detail is needed and coarser tokens
                   elsewhere. We adapt pretrained diffusion transformers to LoT
                   layouts through a patch-wise asymmetric flow parametrization
                   and embeddings for multiresolution tokens, preserving
                   full-resolution flow prediction at every denoising step while
                   processing only a reduced token sequence. LoT Diffusion
                   enables layout-adaptive generation while preserving
                   pretrained generative priors. We demonstrate LoT with layouts
                   derived from semantic masks, bounding boxes, texture
                   variance, and depth-of-field cues, as well as agentic plans.
                   Across image and video generation, LoT offers favorable
                   quality-efficiency tradeoffs, with significant speedups
                   determined by the layout's token budget. Our project website
                   is at https://georgenakayama.github.io/lotdiffusion/.",
  month         =  oct,
  year          =  2026,
  archivePrefix = "arXiv",
  primaryClass  = "cs.CV"
}
```

**Built on (these references are also in the paper):**
- Chen et al., *Asymmetric Flow Models*, arXiv:2605.12964, 2026. The recovery step LoT uses comes from this work.
- Peebles and Xie, *Scalable Diffusion Models with Transformers* (DiT), 2023. The transformer design I used for the baseline.

**Data and tools:**
- MNIST handwritten digits.
- CamVid: Brostow, Fauqueur and Cipolla, *Semantic object classes in video: A high-definition ground truth database*, Pattern Recognition Letters, 2009. I do not redistribute the data.
    - Kaggle Dataset: [CamVid (Cambridge-Driving Labeled Video Database)](https://www.kaggle.com/datasets/carlolepelaars/camvid)
- COLMAP: Schoenberger and Frahm, *Structure-from-Motion Revisited*, CVPR 2016.
- Core Python Libraries: NumPy, PyTorch & Torchvision for ML, polars and seaborn for data analysis.

**How this was built:** In the world of Claude and other many powerful large-language models, I believe it's easy to submit to anything they generate for you whether it's code or writing your essay last minute. I used Claude as a way to engage with another tool while discussing the paper and its results, learning how to approach difficult reading and machine learning, and incorporate what I learned into code and practice. I worked with Claude to write the project scaffold, test files, and explanations while I wrote many of the scripts and transformer code that backed the LoT and engaged with the material that I was unfamiliar with but willing to learn about. All the experiments and data analyses were run by me.