---
title: FoodVision AI
emoji: 🥝
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
pinned: true
---

# FoodVision AI

[Open FoodVision](https://foodvision-ai.vercel.app)

Photograph one dish, check the suggested food and enter the weight you ate. FoodVision recognizes 34 foods and calculates estimated energy, macronutrients and micronutrients. The food library works without a photo. Camera access requires HTTPS or localhost.

The model can misidentify food, even at high confidence. It cannot infer portion weight, allergens, hidden ingredients or medical suitability. Check the dish and recipe assumptions before using a result.

[Release evidence](docs/validation.md) · [Deployment and rollback](docs/operations.md) · [Class order](data/labels.json) · [Evaluation sources](docs/evaluation.json)

## Choose a model or try the photo library

Open **Food library → Try photos**, find a dish and tap any of its ten examples or drag it to the drop zone. The 340 examples are served locally with author and license links. Use the photo review screen to choose a model, then press **Analyze photo**. Change models after a scan to run the same image again. Each analysis sends only the image and model key. Choosing **Nutrition** still supports manual lookup.

- **FoodVision** is the default. Its classifier learned from 512 additional photographs, using a frozen CLIP encoder and a class-balanced ridge regression model. On 68 separate photos covering all 34 dishes it ranked 49 correctly, compared with 36 for the original CLIP classifier.
- **CLIP ViT-B/32** is the original zero-shot comparison model. It compares the image to text descriptions.

Neither model recognizes every dish reliably. The app requires confirmation for weak or conflicting results and can decline unrelated photos. Consult [the model report](docs/recognition.md) before interpreting these scores.

## Run locally

Use Python 3.12 on Linux. The default inference path needs a CPU, roughly 90 MiB of local model storage and no API key. The first setup fetches a public, revision-pinned ONNX artifact. A checksum failure stops the download.

```bash
git clone https://github.com/karthik-vana/FoodVision-AI.git
cd FoodVision-AI
git switch release/foodvision-reliability  # until merged
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes -r requirements.lock
python -m pip check
python -m scripts.fetch clip
gunicorn app:app --bind 127.0.0.1:3000 --workers 1 --threads 4 --timeout 90
```

Open [localhost on port 3000](http://127.0.0.1:3000/). Try a sample, drop a photo or choose **Food library**. Samples run through the same classifier. Adjust the serving from 1 to 2,000 whole grams. **Change food** preserves that weight. **Sources & recipe assumptions** links to the reference foods.

## How it works

1. The browser checks dimensions, lighting and detail, then previews a local object URL. Only analysis sends a photo. The server validates one still JPEG, PNG, WebP or BMP in memory, checks its actual format, applies EXIF orientation and enforces pixel and size limits.
2. Flask loads and warms verified weights once per process. ONNX Runtime compares the image with frozen text embeddings for 34 dishes, 11 other food categories and 16 non-food categories. The trained classifier reranks the supported dishes without overriding the non-food screen. A weak or conflicting score prompts confirmation. Unrecognized images can be retried or corrected manually.
3. The API returns a decision and up to five model scores. Confidence is relative to this vocabulary. Nutrition and manual corrections run in the browser from the same [catalog](data/nutrition.json). The app saves only the theme preference on the device. The server neither stores uploaded files nor sends photos back in responses.
4. Optional Redis holds signed, short-lived prediction summaries. With Redis disabled or unavailable, the service computes predictions locally. No external inference API or analytics service is required.

## HTTP interface

| Route | Contract |
| --- | --- |
| GET / | Analyzer, library, camera and help. Existing /home and /about links still work. |
| GET /api/foods | Foods keyed by slug, per-100 g nutrients, sources, loaded models and configured default |
| POST /predict | Multipart field `image`, optional `model`. Returns JSON with `decision`, `model`, `cached` and `alternatives` containing food slugs and confidence scores. |
| GET /health | Process liveness |
| GET /ready or /api/status | 200 when the default classifier and screening model are loaded, otherwise 503 |
| GET /metrics | Aggregate process metrics. Requires a configured bearer token. |

```bash
curl -fsS http://127.0.0.1:3000/ready
curl -fsS -F image=@static/images/classes/pizza.jpg http://127.0.0.1:3000/predict
python -m scripts.release --smoke-local 3000
```

Decisions are `match`, `uncertain`, `unsupported` and `nonfood`. The last two carry no alternatives. API clients upgrading from the original HTML results page must consume JSON and obtain nutrition from /api/foods. Check [limits and errors](docs/operations.md) before integrating.

## Verify changes

The browser suite starts its own local Gunicorn process. Use Node 24 with the Python environment active. Install the browser system libraries only on a suitable test machine.

```bash
python -m unittest discover -s tests -v
npm ci --ignore-scripts
npm audit --audit-level=high
npx playwright install --with-deps chromium firefox webkit
npm test
# With a separate local instance running on port 3000
python -m scripts.load_test --port 3000
node scripts/vitals.cjs
```

See [validation](docs/validation.md) for the independent model comparison, historical reports, licensed image manifest, nutrition rebuild, measurement protocol and known gaps. For local experiments with the three original models, install `requirements-ml.txt`, fetch the weights and set `ENABLED_MODELS=vgg16,custom_cnn,resnet` before starting Gunicorn. These models use substantially more memory. Keep TensorFlow out of the free serverless deployment.

## Credits

Created by [Karthik Vana](https://github.com/karthik-vana) for the Viharatech EdTech engineering initiative. All rights reserved for the original project. Third-party materials retain their own terms.

- [OpenAI CLIP](https://github.com/openai/CLIP) and [Xenova ONNX conversion](https://huggingface.co/Xenova/clip-vit-base-patch32) under the MIT license. The image encoder downloads separately. The trained classifier is in data/foodvision.npy.
- USDA FoodData Central, SR Legacy, April 2018. Public-domain reference data. Recipe weights are project assumptions.
- Local [DM Sans](static/fonts/OFL.txt), [Lora](static/fonts/OFL-Lora.txt) and [Lucide](static/LUCIDE-LICENSE.txt) assets. The hero and some sample illustrations were AI-generated. The evaluation uses separate photographs from Wikimedia Commons. The training and holdout manifests include credits. Gallery credits are linked inside each dish and recorded in its static/gallery folder. The original evaluation manifest links to the Commons source pages.
