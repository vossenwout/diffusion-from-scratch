# Diffusion from scratch

Allows training of diffusion models from scratch to generate Pokémon sprites.

How to train:
1. `uv sync`
2. `uv run scripts/train.py` 

Example train run:
`uv run scripts/train.py --model-config-path configs/model/medium_transformer.yaml --formulation-config-path configs/formulation/flow_matching.yaml --run-id fm-medium-dit-ema`


For more info in training args check:
`uv run scripts/train.py --help`


## 'Diffusion' Formulations:

Following training/sampling formulations are supported
- **DDPM**: 
- **EDM**: 
- **Flow Matching**

See: 
- **samplers**: `src/diffusion_from_scratch/sampler.py`
- **loss functions**: `src/diffusion_from_scratch/loss.py`

## Models Implemented:
- **Unet**: `src/diffusion_from_scratch/models/diffusion_unet.py`
- **DiT**: `src/diffusion_from_scratch/models/diffusion_transformer.py`

