# Browser demo (old synthetic model)

> This page still runs the earlier synthetic model. Replace it after training on real trace windows.

Public demo: **https://tempra-failure-prediction.vercel.app**

The `web/` directory is a static application with real inference using the trained synthetic checkpoint. It has no backend, credentials, analytics or cloud-control integration. Inputs are processed locally in the visitor's browser. Only synthetic weights, examples and measured metrics are published.

The JavaScript implementation in `web/inference.mjs` evaluates the same causal convolution blocks, PyTorch GRU reset/update/new gates, fusion, temporal attention and classification head. It uses standard JavaScript arithmetic. Tests compare all 100 independent-seed task windows against PyTorch-generated probabilities and attention with absolute tolerance `1e-5`; this export's maximum probability difference was below `8e-8`.

The website computes all displayed task scores from exported weights. Fixture expectations are used only by tests. Visitors can select workloads, filter risk levels, inspect resource and event histories, submit a custom fixed-length JSON window, and download a prediction. Custom inputs can be outside the training distribution; their outcomes are unknown. Recommendations never execute actions.

## Local use

```bash
python -m http.server 8765 --directory web
node --test web/inference.test.mjs
```

Open `http://localhost:8765`. No Node dependencies or build step are needed.

## Vercel deployment

`vercel.json` publishes only `web/` and requires no build or installation command. Security headers restrict scripts and network connections to the same origin. The `.vercel/` local project link is excluded from Git; no deployment token is committed.

```bash
vercel deploy --prod
```

Deploy from the repository root after authenticating to your own Vercel account. This website requires no paid server or inference API; account plan and usage rules still apply. Source hosting remains in GitHub.

The project is connected to `faoziafariha/tempra-failure-prediction` in Vercel. Production branch pushes can deploy updates using the committed static configuration. The public production alias is intended for interviews; deployment-specific preview URLs may require Vercel authentication.
