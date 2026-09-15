 Yes, the overall plan is good, with one adjustment: don’t implement the original DDPM U-Net literally
 before continuing EDM. Read DDPM’s architecture material to understand conditioning and residual
 blocks, then build a small diffusion U-Net compatible with your EDM code.

 Your main.py already implements the core EDM training formulation reasonably closely:

 - Log-normal sampling of sigma
 - Adding Gaussian noise as x = y + sigma * noise
 - c_skip, c_out, c_in, and c_noise
 - EDM loss weighting
 - Clean-image prediction through D_theta

 The next missing component is F_theta.

 Recommended progression

 ### 1. Refactor your plain U-Net

 Before adding diffusion features:

 - Add padding=1 to all 3×3 convolutions.
 - Remove center cropping.
 - Verify 32×32 → 32×32.
 - Refactor repeated operations into blocks.
 - Use a smaller channel schedule initially, such as:

 ```text
   32 → 64 → 128 → 256
 ```

 Your current 64 → 1024 U-Net is relatively large for experimentation.

 ### 2. Read the DDPM architecture section

 Focus on learning:

 - Residual blocks
 - Sinusoidal timestep embeddings
 - Injecting the embedding into every residual block
 - Group normalization
 - Attention at selected resolutions

 You do not need DDPM’s complete probabilistic derivation yet because you are currently following EDM’s
 training parameterization.

 A minimal conditioned residual block should conceptually do:

 ```python
   def forward(self, x, noise_embedding):
       h = conv(activation(norm(x)))
       h = h + projected_embedding
       h = conv(activation(norm(h)))
       return h + skip_projection(x)
 ```

 ### 3. Turn U-Net into a noise-conditioned network

 Replace:

 ```python
   def forward(self, x):
 ```

 with:

 ```python
   def forward(self, x, c_noise):
 ```

 Compute one embedding near the beginning:

 ```python
   embedding = sinusoidal_embedding(c_noise)
   embedding = embedding_mlp(embedding)
 ```

 Pass that embedding into every residual block in both paths and the bottleneck.

 The network should satisfy:

 ```python
   F_theta(x, c_noise).shape == x.shape
 ```

 For CIFAR-10, that means three input and output channels.

 ### 4. Connect it to EDM

 Your placeholder:

 ```python
   def F_theta(x: Tensor, sigma: Tensor) -> Tensor:
       return torch.zeros_like(x)
 ```

 should eventually become approximately:

 ```python
   def F_theta(x: Tensor, noise_condition: Tensor) -> Tensor:
       return model(x, noise_condition)
 ```

 Your D_theta function already passes c_noise(sigma) as the second argument.

 Issues in the current code

 ### Weighted MSE broadcasting

 This expression is currently problematic:

 ```python
   loss_w * ((y - y_pred) ** 2).sum(dim=(1, 2, 3))
 ```

 It works because both tensors have shape [B], but summing pixels makes the loss scale with image size.
 EDM defines an expected squared L2 norm, so that is mathematically defensible; using a per-sample mean
 can nevertheless make optimization scales easier to manage. Either is possible, but know the
 distinction.

 More importantly, name the argument something other than the function:

 ```python
   def weighted_mse(weight: Tensor, y: Tensor, y_pred: Tensor) -> Tensor:
       per_sample_loss = ((y - y_pred) ** 2).sum(dim=(1, 2, 3))
       return (weight * per_sample_loss).mean()
 ```

 ### Device selection bug

 In scripts/main.py:

 ```python
   if torch.mps.is_available():
       torch.device("mps")
 ```

 does not modify device. Use:

 ```python
   if torch.mps.is_available():
       device = torch.device("mps")
 ```

 ### DataLoader

 Training should eventually use:

 ```python
   DataLoader(
       train_dataset,
       batch_size=...,
       shuffle=True,
       drop_last=True,
   )
 ```

 What to postpone

 For the first working model, omit:

 - Attention
 - Class conditioning
 - Classifier-free guidance
 - Data augmentation
 - EMA
 - EDM’s full sampler refinements
 - Exact SongUNet compatibility

 First aim for:

 ```text
   padded U-Net
   + residual blocks
   + noise embedding
   + EDM preconditioning
   + EDM weighted loss
   + simple Euler sampler
 ```

 Then compare against SongUNet to identify what architectural details you omitted.

 So yes: read the DDPM architecture section now, but keep EDM as the source for your training
 objective, preconditioning, noise distribution, and eventual sampler. DDPM is mainly serving as an
 architectural bridge between your plain U-Net and EDM’s SongUNet.
