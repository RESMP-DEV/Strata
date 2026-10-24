# Flint RCO-224 MXFP4 attribution and citations

## Flint model and weights

Recursive. *Recursive Flint*. Hugging Face model
`RecursiveSI/flint`, revision
`2a247be0c0aec895ccb0ac7ca92229ec6df37288`, Apache-2.0.
Developer: Recursive. This release is a third-party derivative and is not
endorsed by Recursive.

## RCO method

Michael Helcig and Dan Alistarh. "Model Compression with Exact Budget
Constraints via Riemannian Manifolds." arXiv:2605.00649, 2026.
Reference code: `IST-DASLab/RCO`, pinned revision
`9a1e09c07d468109cbe60a1b87d5036034a79d10`, Apache-2.0.

This build adapts RCO's budgeted expert-pruning objective to Flint's 47 routed
MoE layers. The selected mask comes from an exact quantized leave-one-out
search under GPTQ-MXFP4 dequantized weights with deployed sigmoid top-6
re-routing. It does **not** run the stock projected Gumbel-STE optimizer.
That distinction must stay in the model card and third-party notices.

## GPTQ

Elias Frantar, Saleh Ashkboos, Torsten Hoefler, and Dan Alistarh. "GPTQ:
Accurate Post-Training Quantization for Generative Pre-trained Transformers."
International Conference on Learning Representations, 2023.
arXiv:2210.17323. https://arxiv.org/abs/2210.17323

The pruned 224-expert BF16 checkpoint is calibrated with GPTQ on the native MLX
MXFP4 grid, group size 32, safe-scale search, 256 calibration windows of 2,048
tokens.

## MLX and MLX-LM

Apple Machine Learning Research. MLX, https://github.com/ml-explore/mlx, and
MLX-LM, https://github.com/ml-explore/mlx-lm. This release uses the
RESMP-DEV MLX-LM fork for the Flint model adapter and serving surface.

## MXFP4 format

Open Compute Project. *OCP Microscaling Formats (MX) Specification v1.0*,
2023. The artifact uses E2M1 4-bit elements, group size 32, and E8M0 scales.

## Citation form for the model card

The model card must include BibTeX entries for Helcig and Alistarh, Frantar et
al., Recursive Flint, and MLX. Do not omit the RCO adaptation note, the
upstream revision, or the Apache-2.0 attribution.
