# FoodVision Plus and model comparisons

## What users see

FoodVision Plus is the default. The first supported prediction opens the dish and nutrition panel immediately. The interface flags weak scores and leaves the ranked list and manual corrections available. Non-food and unsupported responses show no dish.

The percentage is the selected model’s relative score. It cannot measure nutritional accuracy or establish the probability of a correct identification on the user’s own photos. The decision rule flags scores below 80%, a lead below 15 percentage points, or disagreement with the screening model or a screening score below 50%.

## Same images, different classifiers

[Machine-readable results](benchmarks/release.json) · [68 photographs](holdout.json) · [Earlier evaluation](evaluation.json) · [Training manifest](training.json)

| Model | First choice, 68 photos | First choice, 64 earlier photos |
| --- | ---: | ---: |
| FoodVision Plus | 51 (75.0%) | 53 (82.8%) |
| FoodVision | 49 (72.1%) | 48 (75.0%) |
| CLIP | 36 | 44 |
| ResNet50, retrained | 26 | 22 |
| VGG16, retrained | 22 | 20 |
| VGG16 | 21 | 14 |
| Custom CNN | 9 | 5 |
| ResNet50 | 2 | 2 |

These are first choices among the 34 supported classes, before rejection. The first set covers all 34 dishes with two photos each. The second covers 26. Both were kept separate from fitting. Both have been used to compare releases and refine screening. This limits what the scores can tell us about new users and new photos.

FoodVision Plus improved macro-F1 from 0.660 to 0.687 on the 68 photos. Ten-bin calibration error fell from 0.109 to 0.089. One of the 14 high-confidence matches was wrong. Of 68 foods, the interface displayed the right food first on 51, displayed a different dish on 16 and declined one. On the 18 non-food controls the default rejected all 18. The other models use CLIP screening alone and missed three of those objects.

On the 340 gallery examples, the default displayed 267 correct first choices and 334 correct dishes among the five alternatives. Kulfi and butter naan each ranked first on only two of their ten examples. Gallery photos are product examples. These results do not establish the accuracy of arbitrary uploads.

## Training and selection

- I used the 510 entries from the earlier training manifest that still matched their SHA-256 pins. The two excluded files are identified in scripts/train_plus.py. The gallery, evaluation photos and user uploads never enter these fits.
- FoodVision Plus uses a center crop processed by CLIP ViT-B/32 and a resized whole image processed by SigLIP 2. The two frozen encoders produce 512 and 768 normalized features. Each encoder contributes text scores and two regularized visual classifiers. Training fits a nonnegative blend by class-balanced log loss on five folds grouped by photographer. The final linear classifier combines these terms into one matrix. This is training of new classification layers, with no changes to either encoder.
- Both encoders compare the image to a common list of 61 descriptions. The decision rule uses the average of their similarity scores. An individual non-food winner triggers rejection if the combined score of the 34 foods is below 50%. For another food outside the library, the corresponding cutoff is 20%. I changed the latter cutoff from 50% after finding generic descriptions such as mixed meals could suppress real matches. I also reviewed cases where the empty plate description beat each food while most of the score still belonged to food. These heuristics need validation on new images.
- The three older networks use compact ONNX graphs derived from the verified H5 files. They retain their original class order and preprocessing. Kernels use per-output 8-bit storage, with floating-point arithmetic. Small differences from TensorFlow are possible.
- I also retrained the final classification layers on pooled activations and output scores from each frozen network. I kept the original networks available for comparison and added retrained choices only where both evaluation sets improved. VGG16 gained one first choice on the all-class set, though macro-F1 fell from 0.294 to 0.250. The Custom CNN retrain fell from 9 to 4 correct on the 68-image set, despite improving from 5 to 8 on the earlier set.

## Reproduction

Use the README setup. Install the optional ML packages for rebuilding text embeddings or exporting the original checkpoints. These commands fetch public model and image files and verify their hashes. The training and refit commands write to .cache. The default server reads only the reviewed artifacts pinned in the source code.

```bash
python -m scripts.fetch clip siglip
OPENBLAS_NUM_THREADS=1 python -m scripts.train_plus
for name in resnet custom_cnn vgg16
do
  OPENBLAS_NUM_THREADS=1 python -m scripts.refit "$name"
done
OPENBLAS_NUM_THREADS=1 python -m scripts.release_eval
```

The offline prompt generator is `python -m scripts.siglip_prompts`. It uses the pinned text encoder and tokenizer. The deployed server only needs the resulting prompt matrix and image encoder. Keep the original manifests intact if a public source changes or becomes unavailable.

---


# Historical evaluation at 4ee7196

The following results and confirmation behavior describe the previous build. The current interface opens the top suggestion immediately.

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
