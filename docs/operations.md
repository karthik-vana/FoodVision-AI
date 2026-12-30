# Release, monitoring and rollback

## Acceptance checks

Use a reviewed commit. Require a green **Verify FoodVision** job for that SHA. It installs hash-locked production packages, verifies the model, runs the service and Playwright suites, checks dependency advisories, builds the Docker image as a non-root runtime and exercises real HTTP uploads. A failed build or a readiness error blocks promotion. Check the [validation report](validation.md) for scope and residual risks. A working deployment alone cannot establish accuracy on unsupported dishes, nutritional precision, accessibility conformance or capacity for sustained traffic.

Record the source SHA, deployment ID, production aliases, last known-good deployment and any environment changes before routing users. Keep the existing GitHub branch protections. Review real inference and the catalog in the intended environment. Avoid adding paid infrastructure. Confirm current quotas, hosting terms and free-plan eligibility before release. Free capacity has no guaranteed availability.

## Vercel

The repository is linked to the existing FoodVision AI project. Its deployment configuration uses Flask, a 60-second function limit, a build-time checksum-verified download and explicit inclusion of the ONNX model. Vercel uses requirements.txt. Keep the smaller CPU runtime and avoid enabling TensorFlow on this target. Keep production and preview configuration consistent. The serverless upload budget is 4 MiB per file. A platform body limit can reject larger requests before Flask responds.

The six core choices plus the retrained networks share two encoders and three original CNN sessions. To fit Vercel's function size limit, only the three compact CNN files are fetched on first selection from GitHub commit `41c76621e64a6cf846b15f3315308f36d52ea0b4`. Only fixed public weight URLs are requested. No photo, filename or user identifier goes to GitHub. A timeout or digest mismatch returns 503 for that choice. Inspect `on_demand` in /ready and run a real upload for each model. Docker has no runtime download dependency.

1. Push the release branch and check the connected preview build log for `Verified clip` and `Verified siglip`. Compare the deployment source SHA to the commit under review. Do not promote an old preview because it has a similar name.
2. Test the protected preview while signed in or via an authorized expiring share link. Keep access links out of logs, issues and source control. Verify a real pizza upload, an immediate result on a weak match, manual correction, serving changes and a rejected upload. Check all three JSON read endpoints below.
3. From the existing project, use **Promote to Production** on the verified deployment if it is eligible. If Vercel requires a rebuild, confirm the same commit and production settings, then wait for the production build. A normal merge to the connected production branch can also trigger a deployment. Review that revision separately.
4. Verify the public domain from a fresh unauthenticated session. From the repository root run the following checks against the production alias.

```bash
python -c "from scripts.release import smoke; smoke('https://foodvision-ai.vercel.app')"
curl -fsS https://foodvision-ai.vercel.app/ready
```

The smoke test exercises /health, /ready, /api/foods and multipart /predict. Expect all listed models, including plus, foodvision and clip, to be available, 34 records, a pizza match and 266 kcal per 100 g for that reference food. In the browser change the weight to 200 g and verify 532 kcal. Select another food, verify updated ingredients, and return to the analyzer. No load tests should target the hosted service.

**Rollback on Vercel.** If the alias serves a bad release, choose the recorded known-good production deployment under Deployments and use **Instant Rollback** when offered. Otherwise redeploy the reviewed last-good SHA and promote only after testing. Check that the alias points to the intended ID and repeat the smoke test. For FoodVision Plus, the previous verified working Vercel deployment was `dpl_2dnFdX4QrXCocpftRG4jLsxYeFqs` at commit `4ee7196d75d062fdc58fdf042ab8c76caf176318`. Use the smoke check from that revision after rolling back. Keep the separate existing Space available and use the verified Docker image or an approved earlier build during recovery. Never assume a failed deployment can be restored. Reconcile the source via a revert PR before another automatic production deploy.

## Docker and the existing Hugging Face Space

```bash
docker build -t foodvision:local .
docker run --rm -p 127.0.0.1:7860:7860 foodvision:local
# Another terminal, after readiness
python -m scripts.release --smoke-local 7860
python -m scripts.load_test --port 7860
```

The build downloads both encoders from their pinned revisions and includes all compact CNNs. The HTTP process uses one worker, four threads and UID 1000. For local rollback start the previous tested image by digest with the previous configuration and repeat the smoke test before switching traffic.

The optional release script targets only [the existing Docker Space](https://huggingface.co/spaces/karthik-vana1/FoodVision-AI). Run `python -m scripts.release` for a read-only hardware and revision check. Record the full Space SHA. Verify both requested and current hardware are CPU Basic. The script refuses an unexpected head or hardware. It adds or updates tracked runtime files and leaves unrelated Space files alone. The Docker context uses an allowlist.

After approval and merge, use **Actions → Verify FoodVision → Run workflow** on main with the expected Space SHA and a narrowly scoped `HF_TOKEN` supplied as a GitHub Actions secret. Leave the input empty for verification only. Alternatively, in a clean checkout with a securely injected token, run the following commands. Never put the credential in chat or the command line.

```bash
python -m pip install huggingface-hub==1.33.0
python -m scripts.release --deploy "$EXPECTED_SPACE_SHA"
```

The script waits for the new revision and exercises the live API. On a timeout or build error inspect Space logs and hardware before retrying. Do not enable paid upgrades or create a second Space.

**Rollback on Spaces.** Confirm the failing commit is still at the head, then use the Space history to revert that deployment commit or use a standard Git revert on the Space repository. Preserve intervening changes and avoid force pushes. Verify the rebuilt runtime SHA and hardware. Test the endpoints of the restored version. The older HTML app has a different API, so test it through its own upload page. An older revision may reintroduce the original security and privacy issues.

## Limits and operations

| Setting | Behavior |
| --- | --- |
| FOOD_MODEL | Defaults to plus. Choose a key from /api/foods. CLIP screening remains mandatory. |
| ENABLED_MODELS | Defaults to all models. Supply a comma-separated subset without spaces to restrict choices. The default and CLIP remain enabled. |
| RATE_PER_MINUTE | Defaults to 30 prediction attempts per source address per fixed minute per process. A keyed address digest is kept only in memory. |
| TRUSTED_PROXY_HOPS | Defaults to 0. Set only for a verified chain of trusted proxies that overwrites incoming forwarding headers. Shared addresses can share a quota. |
| REDIS_URL and CACHE_KEY | Optional. Use a private TLS Redis endpoint and a random secret of at least 32 characters. Both are required to enable caching. |
| METRICS_TOKEN | Optional. Set a strong unique secret. GET /metrics requires Bearer authorization and otherwise returns 404. |

Do not log uploads, filenames, credentials, request bodies, photo hashes or share URLs. Review platform log retention separately. Cache keys use HMAC over image bytes, declared type and model versions. Signed summaries contain only a decision and up to five class scores, with a five-minute expiry. Redis errors trigger 30 seconds of backoff. The new app ignores legacy keys. If an old deployment shared Redis, confirm previous image-bearing entries have expired or arrange targeted removal with the owner. Never flush a shared instance.

Each process admits two concurrent scans, waits at most two seconds for a slot, then sends 503 with Retry-After. Liveness remains separate from model readiness. Uploads are limited to 10 MiB outside Vercel, at most 16 million pixels and 64–8192 pixels per edge. Enforce matching limits and timeouts at any upstream ingress. A 400, 413, 415 or 422 calls for a corrected request. Cross-site browser submissions get 403. On 429 or temporary saturation honor Retry-After. If /ready stays unavailable, verify weight digests and the configured default, then roll back if necessary. Manual lookup remains available when inference fails.

Poll /metrics from trusted infrastructure only. Counters cover prediction responses, cache hits, matches, uncertain results, unsupported and non-food decisions. Latencies cover the last 1,024 requests and include errors. CPU and resident memory refer to that process. Counters reset on restart and do not aggregate across instances. A sustained rise in 5xx responses or latency warrants investigation. A shift in abstentions calls for new labeled evaluation. These signals cannot measure accuracy. No external metrics store, alerting subscription or global quota service is provisioned.
