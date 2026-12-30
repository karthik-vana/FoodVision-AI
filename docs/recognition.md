# FoodVision classifier and gallery

## What changed

Two classifiers share the same quantized CLIP ViT-B/32 image encoder. The optional original CLIP path scores a fixed vocabulary. The new default uses a class-balanced linear ridge classifier trained on frozen image embeddings and combines its logits with the original prompt scores. Only the mass assigned to the 34 supported dishes is redistributed. Training does not change the image encoder. The small, checksum-pinned classifier adds about 69 KiB to the application.

## Evidence

| Dataset | Model | Correct first choice | Macro-F1 | ECE, 10 bins | Brier |
| --- | --- | ---: | ---: | ---: | ---: |
| [68 photos, 34 foods](benchmarks/holdout-comparison.json) | CLIP | 36/68 (52.94%) | .468 | .112 | .604 |
| Same photos | FoodVision | 49/68 (72.06%) | .660 | .109 | .400 |
| [64 earlier photos, 26 foods](benchmarks/evaluation-comparison.json) | CLIP | 44/64 (68.75%) | .629 | .130 | .430 |
| Same photos | FoodVision | 48/64 (75.00%) | .662 | .114 | .302 |

These are closed-set scores before abstentions. Metrics use the same calculation as the [first comparison](validation.md). Two test photos per dish cannot characterize a wide range of recipes, restaurants, lighting and phone cameras. The earlier set was used for model selection. Neither evaluation establishes accuracy on an individual upload.

## How results are displayed

An automatic suggestion needs a top score of at least 0.80, a lead of at least 0.15 and agreement with the original screen, which must score the same dish at least 0.50. A non-food winner stops analysis. If a food outside the library wins and supported photos account for under half the total score, the service abstains. Other ambiguous inputs offer up to five choices. The selected model and image together determine the result. The gallery label is never sent as a hint.

The original decision rule made six wrong automatic matches among 33 accepted images on the new set. The stricter confirmation rule was chosen after seeing that result. The following policy counts are descriptive and require validation on fresh photos. The trained weights were frozen before scoring the test images.

| Default model | Automatic, correct | Required confirmation | Declined | Correct dish among displayed choices |
| --- | --- | ---: | ---: | ---: |
| 68 new photos | 18, of which 16 correct | 46 | 4 | 59/68 |
| 64 earlier photos | 20, all correct | 41 | 3 | 55/64 |

Of 18 separate non-food controls, 15 were rejected and three required confirmation. None triggered an automatic food result. Automatic matches can still be wrong. Check the food and serving before using a nutrition estimate.

## Data and training

- [512 training photos](training.json) cover all classes, with different counts per dish. Five folds group examples by credited author. The fit uses inverse class frequency and chooses regularization, blending and temperature by class-balanced out-of-fold log loss. The selected penalty was 0.05, visual weight 35.816 and temperature 2.2. The split, parameters and source images are independent of individual users.
- [68 holdout photos](holdout.json) were selected separately from the training and gallery images. The older [evaluation manifest](evaluation.json) remains separate. The selection process included visual checks, exact source and file comparisons, perceptual hash screening, and removal of training examples from the same author and upload date as a new holdout image. Distinct photographs can still depict similar subjects. Coverage is limited and the original pretraining corpus cannot be inspected for overlap.
- The 340 gallery photos are for interactive practice. Each group has 10 distinct files plus an index linking to the photographer, Wikimedia Commons page and original license. Images were resized, stripped of metadata and converted to WebP. These adaptations retain each source license. Training and evaluation source files are referenced by URL and SHA-256. License terms apply individually. The gallery test exercises the actual decoder and both classifiers without feeding labels into inference.

## Reproduce locally

Start with the README environment and verified CLIP artifact. The following commands download public thumbnails on first use, verify hashes and store the photos in ignored local cache directories. Supply an existing directory of SHA-256-named JPEGs with `--images` to reuse downloads. A changed or unavailable source requires review. Never substitute an unverified image under an existing hash.

```bash
OPENBLAS_NUM_THREADS=1 python -m scripts.train
python -m scripts.compare holdout
python -m scripts.compare evaluation
python -m scripts.check_gallery
```

Training writes .cache/foodvision.npy. Review the new weights separately before replacing the shipped classifier and SHA-256 pin. Small numerical differences between CPU implementations are possible. The comparison reads the shipped model. Per-image rows contain ground truth, closed-set winner and user-facing decision. The legacy TensorFlow models remain available in the research configuration documented in the README.
