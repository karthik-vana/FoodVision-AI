# Initial FoodVision release evidence

This report describes the first CLIP release at 447342e. See [the next evaluation](recognition.md) for the trained model, current decision policy, all-class holdout and photo library.

Reviewed 30 December 2026 against baseline [9e27087](https://github.com/karthik-vana/FoodVision-AI/tree/9e2708715721da17aa7ebb21fab6623f6f5b8024). Treat this as a limited recognition service for one dish at a time. The results below do not establish real-world accuracy across all classes.

## Findings and changes

| Priority | Finding | Change and verification |
| --- | --- | --- |
| Critical | The upload path trusted parts of the filename and could retain a base64 photo in Redis and the response. The development server enabled debugging and used a static secret. | One in-memory multipart file, content/extension/MIME checks, dimension and format limits, no echoed image, no session secret, same-origin policy and generic errors. Tests include malformed, spoofed, animated, truncated and oversized files. |
| Critical | Configured models could appear healthy before they were usable. Lazy downloads lacked integrity guarantees. The original Docker image did not guarantee local weights. | Verify revision and SHA-256, reject invalid tensors, warm up once and check actual loaded models. Separate liveness and readiness. Exercise an unavailable model and a real HTTP prediction. |
| High | A closed classifier always picked one of 34 foods. Runtime preprocessing differed from training. Claims in the old README conflicted with the training code, saved models and reports. | Compare artifacts on a fresh set, match the trainers, screen non-foods and abstain on unsupported or weak examples. |
| High | Two nutrition stores, inconsistent units, mixed serving bases and missing slug matches gave confusing results. | Rebuild from one pinned source, validate every slug and recipe weight, expose source links and preserve portions on correction. |
| High | A separate entry screen, repeated page loads and remote fonts and UI libraries delayed interaction. | One analyzer with local assets, real file/camera review, accessible dialogs, cancellation, retry, an offline-capable inference engine on the server and client-side serving updates. |
| Operational | Unbounded expensive requests and missing aggregate diagnostics made failures hard to investigate. | Add bounded inference, rate limiting, short Redis timeouts, aggregate metrics and repeatable CI and release checks. |

## Historical evidence and preprocessing

The three trainer scripts and the class rows of all three checked-in reports agree on the [34 ordered labels](../data/labels.json). Tests compare every position and match the normalized slugs to the nutrition catalog and photos. The legacy weights have 34 outputs and no independently verifiable semantic class metadata. The source order is the best available evidence for their interpretation.

The reports contain 165 test images with examples for 33 classes. Paani puri had no support. The VGG16 report gives 85/165 (51.52%), Custom CNN 40/165 (24.24%) and ResNet50 15/165 (9.09%). The original split, full training data, seeds and artifact lineage are missing. Those figures cannot be independently reproduced. The saved heads use flattening. The reviewed ResNet base was frozen despite the current training script enabling fine-tuning of the final layers.

All three legacy input signatures require 256 × 256 RGB. The directory loaders used nearest-neighbor resizing. VGG16 and Custom CNN use RGB divided by 255. ResNet requires BGR minus [103.939, 116.779, 123.68] in pixel units. The old web path used the common RGB scaling. [The parity check](../scripts/check_resnet.py) compares the correction with Keras on every independent food image. The old resize and scaling scored **4/64**. The corrected artifact scored **2/64**, predicting dal makhani 58 times. Matching preprocessing did not rescue this checkpoint. Available records cannot isolate a training failure or establish that today's code produced the hosted weights.

## Independent comparison

The [frozen manifest](evaluation.json) identifies 64 food photos across 26 classes and 18 non-food photos by SHA-256. The sources are Wikimedia Commons files marked CC0, CC BY 4.0, CC BY-SA 3.0 or CC BY-SA 4.0. Follow each source page for the photographer, license and attribution before reusing any photo. No evaluation images are distributed here.

Selection used capture dates after the 3 March 2026 legacy artifact revision, metadata and visual checks. Exact hashes and perceptual comparisons helped remove duplicates and overlap with project examples. The manifest was fixed before scoring. No evaluation photo was used to train the models or create the prompt vocabulary. Capture dates and unavailable training corpora prevent a proof of zero leakage. This set was used to select the default, so use a new held-out set for any subsequent tuning or confirmation.

There are only 1–5 examples per covered food. Butter naan, chapati, chicken curry, jalebi, kaathi rolls, kadai paneer, kulfi and taquito lack suitable independent examples. The sample is a convenience set, not a representation of production traffic. No fine-tuning was performed. A larger licensed training set, separated by source and near-duplicate group from validation and test data, is needed before training is justified.

### Same 34-way task

Each model saw the same food images. For this comparison scores were conditioned on the 34 supported classes. Macro-F1 averages over classes observed in the ground truth. ECE uses 10 equal-width bins of top confidence. Brier is the mean sum of squared class-probability errors. Smaller calibration errors are better. Each model ran in a separate CPU process with a warm-up. Timings include preprocessing and a forward pass, excluding file decode and transport. Memory is process peak RSS. Shared compute makes these approximate.

| Model | Correct | Top-1 | Macro-F1 | ECE | Brier | Median ms | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [CLIP ViT-B/32](benchmarks/clip.json) | 44/64 | 68.75% | .629 | .130 | .430 | 104 | 240 |
| [VGG16](benchmarks/vgg16.json) | 14/64 | 21.88% | .231 | .522 | 1.203 | 1,035 | 811 |
| [Custom CNN](benchmarks/custom_cnn.json) | 5/64 | 7.81% | .078 | .450 | 1.240 | 77 | 665 |
| [ResNet50](benchmarks/resnet.json) | 2/64 | 3.13% | .010 | .894 | 1.847 | 486 | 1,024 |

Quantized CLIP led on accuracy, macro-F1, calibration and memory. Custom CNN was faster but missed 59 of 64 dishes. CLIP uses a frozen prompt matrix generated by [scripts/prompts.py](../scripts/prompts.py), bicubic center-fit to 224 × 224, channel normalization and CPU inference. The text encoder is unnecessary at runtime.

### What the user experiences

The [full decision policy](benchmarks/screening.json) compares 61 labels. A supported match requires a top score of at least 0.50, a margin of at least 0.15 and agreement with the screening model, whose score must be at least 0.35. These are conservative product heuristics. Scores are relative to the vocabulary and have no guarantee of calibration.

- **29/64 automatic matches**, 28 correct and one wrong. This subset covers only 45% of the food photos.
- **30/64 required confirmation**, with the correct dish first in 15 and among five suggestions in 25.
- **5/64 were declined as unsupported**. Across all 64 foods, the right dish appeared first 43 times and within the displayed set 54 times.
- **15/18 non-foods were rejected**, three required confirmation and none produced automatic nutrition. The controls include animals, vehicles, computers and plants. They cannot estimate the false acceptance rate for arbitrary objects or unseen foods.

## Reproduction

Use the README environment. The optional ML dependencies are for evaluation. The older training scripts also require their own dataset directories, plotting and training dependencies. Preserve the current hashes when comparing artifacts.

```bash
python -m pip install -r requirements-ml.txt
python -m scripts.fetch clip custom_cnn vgg16 resnet
for model in clip custom_cnn vgg16 resnet
do
  python -m scripts.benchmark "$model"
done
python -m scripts.check_resnet .cache/evaluation
python -m scripts.screening
```

The first benchmark fetches thumbnails to .cache/evaluation, checks hashes and refuses changed files. A removed or regenerated image can prevent exact reproduction. Keep the frozen manifest intact. Review a new version separately. The per-image triples in the benchmark files give the true slug, zero-based raw winner and score. For CLIP those triples include the extra 27 screening categories.

## Nutrition checks

[Rebuild script](../scripts/nutrition.py) · [FoodData Central](https://fdc.nal.usda.gov/) · [Catalog](../data/nutrition.json)

```bash
curl -fL https://fdc.nal.usda.gov/fdc-datasets/FoodData_Central_sr_legacy_food_csv_2018-04.zip -o sr.zip
python scripts/nutrition.py sr.zip --check
```

The pinned archive rebuilt all 34 entries byte for byte. Each entry supplies 100 g of edible ingredients. Fifteen use single reference foods. Nineteen use documented illustrative mixtures, including a cheese proxy for paneer. The catalog includes ingredient descriptions, weights and FDC IDs. Recipes vary by ingredients, water loss, cooking and oil absorption. No lab analysis or independent dietitian review was performed. The app scales each available nutrient by grams divided by 100. A missing component value makes that nutrient unavailable. Vitamin A uses µg RAE. The chicken_curry and kaathi_rolls slugs now resolve directly. Pizza FDC 173292 gives 266 kcal at 100 g and 532 kcal at 200 g.

## Performance

The same original pizza JPEG and Python 3.12 environment were used with Redis disabled. [scripts/performance.py](../scripts/performance.py) imports the checkout in the working directory, makes one first request and reports the median of the next ten via Flask's test client. The baseline uses the original VGG16 artifact and returns HTML with an embedded photo. The new path loads CLIP at startup and returns JSON. This measures the full application change including the model, response format and startup strategy. It excludes browser, network and hosting overhead.

| Measurement | Baseline | Release |
| --- | ---: | ---: |
| Import and initialization | 4.597 s | 2.096 s |
| /home body | 19,524 bytes | 12,078 bytes |
| First /predict | 12,708 ms | 108 ms |
| Warm /predict median | 647.80 ms | 85.59 ms |
| /predict body | 29,265 bytes | 271 bytes |
| Process peak after requests | 796 MiB | 247 MiB |

The comparison predates final markup, image and busy-queue changes. To reproduce with a sibling baseline checkout containing its original verified VGG16 weights, run these commands in the release checkout with both sets of imports available.

```bash
(cd ../baseline && python ../FoodVision-AI/scripts/performance.py vgg16)
python scripts/performance.py clip --image ../baseline/static/images/classes/pizza.jpg
```

The original immediate admission policy rejected 10 of 12 uploads at six simultaneous clients. With a two-second bounded wait, a fresh local Gunicorn process passed 12/12 requests with two clients and 12/12 with six. Successful response medians in that run were 580 and 1,604 ms respectively. The test now fails on any rejected request. Run against a fresh instance to avoid colliding with the 30-per-minute throttle. One overlapping run with six separate sample checks correctly hit 429. This burst test does not establish sustainable throughput.

The final home page uses a 115 KiB mobile image instead of the 313 KiB full image. Five fresh local Chromium contexts per viewport at 844 px height yielded the following lab samples using the [observer approach](../scripts/vitals.cjs). The checked-in script defaults to three contexts. Layout shifts without recent input are summed over initial load. There is no network throttling or production field data.

| Width | Median LCP | LCP range | Largest observed shift sum |
| --- | ---: | ---: | ---: |
| 390 px | 1.328 s | 1.088–1.592 s | .004 |
| 1,440 px | 2.500 s | 1.464–4.956 s | .006 |

Desktop LCP varied considerably on shared CPU. These short samples cannot establish field Core Web Vitals at the 75th percentile. Real-device INP and sustained performance still need observation.

## Verification boundaries

- The service suite covers all 34 labels, the six gallery images, model and catalog validation, image format checks, malformed requests, capacity and rate limits, protected metrics, a simulated Redis outage and model failures. A mocked Redis client checks signed summaries and absence of photo bytes. No external Redis service is required for release.
- Playwright runs Chromium, Firefox and WebKit. It checks 320, 390, 768, 1,024 and 1,440 px layouts, dark and light themes, a real upload, a weak sample, portion editing, sources, correction, drag and drop, stalled and aborted requests, retry and reset. Chromium uses a test video input. Automated axe checks on selected states include WCAG 2.2 AA rules. Physical devices, screen readers and full manual WCAG conformance remain unverified.
- The production dependency scan reported [CVE-2026-137940](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9) for Pillow 13.0.0 with no fixed version listed. The app excludes TIFF and never invokes the affected ImageMath operations. CI exempts only this advisory. Retest and remove the exception when a patched release becomes available. The TensorFlow research environment is separate from the serving lock.
- Check the [workflow results](https://github.com/karthik-vana/FoodVision-AI/actions/workflows/verify.yml) for the actual release SHA. A local Docker build filled the small shared build volume. Hosted CI independently built and exercised the container. The [runbook](operations.md) describes release gates, monitoring, the optional Space update and rollback.
