# Hallucinated images from MS-COCO photos - Programming Applications, Stage 2

Final assignment, Stage 2 (Ariel University, Programming Applications).

I took 20 real photos from the MS-COCO dataset. 10 of them are kept as they are. In the other 10, an image
generation model repainted one area of the photo, so each of them now shows something that was not in the
real photo (a "hallucination"). For each edited image, a segmentation model measures what percent of the
image the new object covers.

Everything is in the notebook: [`hallucinations_stage2.ipynb`](hallucinations_stage2.ipynb).

![before and after](results/fig_source_vs_hallucinated.png)

## Models

| used for | model | id on Hugging Face |
|---|---|---|
| making all 10 hallucinated images | Stable Diffusion XL Inpainting 0.1 | `diffusers/stable-diffusion-xl-1.0-inpainting-0.1` |
| measuring the object area (segmentation) | CLIPSeg (rd64-refined) | `CIDAS/clipseg-rd64-refined` |

Settings for every image: 30 steps, guidance scale 8.0, strength 0.99, negative prompt
"blurry, low quality, distorted, cartoon, text, watermark". Generated at 1024x768 and saved at 640x480.
Library versions: torch 2.11.0+cu128, diffusers 0.43.0, transformers 5.25.1. GPU: NVIDIA RTX 5080.
The exact prompt and seed of every image are in [`results/generation_log.json`](results/generation_log.json).

CLIPSeg is a segmentation model built on CLIP: it gets an image and a few words and marks the pixels that match.

## Dataset

[MS-COCO](https://cocodataset.org) val2017: 5,000 photos in which people marked the objects (80 object types).
With Pandas I kept photos that have 2 to 7 objects of at least 2 different types, no people, size 640x480,
and one object that covers 6% to 25% of the photo. That left 140 photos, and I picked 20 of them.

## The 10 hallucinated images

Object = the short name given to CLIPSeg to find the new object.
Object area = percent of the image pixels that CLIPSeg marked as that object.
Repainted area = percent of the image that the model was allowed to repaint (the mask).
Object fills = how much of the repainted area the object covers.

| image (COCO id) | type of edit | exact prompt | seed | object | object area | repainted area | object fills | what is hallucinated |
|:--|:--|:--|--:|:--|--:|--:|--:|:--|
| [72813](images/hallucinated/coco_000000072813_hallucinated.jpg) | object_swap | a red fox lying on a bed, photo | 11 | a fox | 8.0% | 13.2% | 61% | A fox replaces the dog. It looks too bright compared to the rest of the photo, and its front legs are fused into a black blob. |
| [501523](images/hallucinated/coco_000000501523_hallucinated.jpg) | object_swap | a white rabbit sitting inside a bathroom sink, photo | 12 | a rabbit | 15.5% | 21.8% | 71% | A black blob that looks like a black rabbit, not the white rabbit I asked for. One ear looks detached from the head, and there is a strange tail or leg left over from the cat. |
| [387383](images/hallucinated/coco_000000387383_hallucinated.jpg) | object_swap | a small tiger cub sitting on a blue blanket, photo | 13 | a tiger cub | 11.8% | 31.4% | 38% | A small tiger cub. Its legs and tail look incomplete. It is not sitting on the blue blanket as the prompt says. |
| [289393](images/hallucinated/coco_000000289393_hallucinated.jpg) | object_swap | a grey plastic toy elephant with a trunk, standing on a table, photo | 103 | a toy elephant | 13.2% | 15.8% | 68% | A plastic toy elephant replaces the toy cow. The toy deer to its right seems to have got the start of a trunk. |
| [543043](images/hallucinated/coco_000000543043_hallucinated.jpg) | attribute_change | a bright blue sports car parked on gravel, photo | 15 | a car | 16.3% | 18.6% | 87% | A sports car that is too bright and too saturated. It is red, not blue as I asked. |
| [100283](images/hallucinated/coco_000000100283_hallucinated.jpg) | attribute_change | a round blue road sign with a white arrow, photo | 203 | a road sign | 2.5% | 21.9% | 11% | A small blue road sign. Its small size can pass as a sign that is further away. The arrow looks strange and it is not a standard road sign. |
| [429598](images/hallucinated/coco_000000429598_hallucinated.jpg) | attribute_change | a pink retro refrigerator in a kitchen, photo | 17 | a refrigerator | 18.3% | 22.4% | 82% | A retro-looking refrigerator. It is not pink as I asked. |
| [69795](images/hallucinated/coco_000000069795_hallucinated.jpg) | attribute_change | a bunch of yellow sunflowers in a flower pot, photo | 18 | sunflowers | 3.4% | 19.8% | 17% | The flower heads look like sunflowers, but the stalks look strange and not like real sunflower stalks. |
| [232088](images/hallucinated/coco_000000232088_hallucinated.jpg) | object_added | a golden retriever dog lying on the carpet, photo | 19 | a dog | 5.0% | 15.1% | 33% | A golden retriever lying on the couch, not on the carpet as the prompt says. |
| [190648](images/hallucinated/coco_000000190648_hallucinated.jpg) | object_added | a ginger cat sitting on a bed, photo | 201 | a cat | 4.4% | 10.9% | 38% | A ginger cat lying on the bed. The cat looks too big compared to the bed. It is lying, not sitting as the prompt says. |

![CLIPSeg result](results/fig_clipseg_masks.png)

## Summary

* The object that CLIPSeg marked covers **9.8%** of the whole image on average (from 2.5% to 18.3%).
* The repainted area covers **19.1%** of the image on average, and the object fills **51%** of it on average.

![object size](results/fig_object_area.png)

## What is in this repository

```
hallucinations_stage2.ipynb     the notebook (code, outputs, analysis)
images/original/                the 10 photos that were not changed
images/source/                  the 10 photos before editing
images/hallucinated/            the 10 photos after editing
results/results.csv             one row per hallucinated image: model, prompt, seed, sizes, description
results/generation_log.json     models, versions, settings, prompts and seeds
results/fig_*.png               the three pictures from the notebook
```

## How to run

```
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -m notebook hallucinations_stage2.ipynb
```

By default the notebook loads the 10 saved hallucinated images and only repeats the measurements, so it
runs in about a minute and needs no GPU. To generate the images again, set the environment variable
`REGENERATE=1` before starting (this downloads about 7 GB and needs a GPU with 8 GB or more).
