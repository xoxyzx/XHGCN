# Clean XHGCN Architecture Draft

This folder is a clean rebuild target for XHGCN. The current version matches
the 0502 PPT-style architecture, with a BotSTHCL-style Euclidean residual after
the Lorentz encoder output is mapped back to tangent space.

## Scope

- Datasets: Twibot-20 and Twibot-22 first.
- Residual connection: after HGNN output is mapped back with `logmap0`, add the
  fused Euclidean feature `h0`, following BotSTHCL's `h + x` pattern.
- Main Lorentz curvature: `c = 0.01`.
- Contrastive view curvatures: `c1 = 0.01`, `c2 = 1.0`.
- Loss: supervised CE + lambda * cross-curvature contrastive loss.

## Feature Fusion

### Twibot-20

Input modalities:

- description embedding: 768 dim
- tweet embedding: 768 dim
- numerical properties: 5 dim
- categorical properties: 3 dim

Each modality goes through its own MLP projection:

```text
des   -> MLP -> 32 dim
tweet -> MLP -> 32 dim
num   -> MLP -> 32 dim
cat   -> MLP -> 32 dim
```

Then concatenate:

```text
h_cat = concat([h_des, h_tweet, h_num, h_cat])  # 128 dim
```

Then pass through a fusion MLP:

```text
h0 = FusionMLP(h_cat)  # 128 dim
```

The previous version used a two-layer fusion MLP:

```text
Linear(128, 128) -> GELU/ReLU -> Dropout -> Linear(128, 128) -> LayerNorm
```

### Twibot-22

Same four-way modality split, but each modality projects to 16 dim:

```text
des   -> MLP -> 16 dim
tweet -> MLP -> 16 dim
num   -> MLP -> 16 dim
cat   -> MLP -> 16 dim
```

Then concatenate:

```text
h_cat = concat([h_des, h_tweet, h_num, h_cat])  # 64 dim
```

Then pass through a fusion MLP:

```text
h0 = FusionMLP(h_cat)  # 64 dim
```

## Hyperbolic Mapping

The fused Euclidean feature is mapped to Lorentz space at the origin:

```text
x0 = expmap0(scale * h0, c)
```

For the clean version, use the same input scaling convention as the previous
implementation unless we explicitly ablate it:

```text
scale = 1 / sqrt(hidden_dim)
```

## Lorentz HGNN

Use the PPT-style origin Lorentz aggregation.

For node `i`, aggregate neighbors plus self-loop:

```text
N_i' = N(i) union {i}
```

Map Lorentz points to the origin tangent space:

```text
v_j = logmap0(x_j, c)
```

Use the Lorentz time component as the weight:

```text
gamma_j = x_j[0]
```

Aggregate in the origin tangent space:

```text
c_i = sum_{j in N_i'} gamma_j * v_j / sum_{j in N_i'} gamma_j
```

Transform and map back:

```text
h_i = MLP_or_Linear(c_i)
x_i' = expmap0(h_i, c)
```

No residual is used inside the Lorentz aggregation layer itself.

After the final Lorentz output is mapped back to tangent space, apply the
BotSTHCL-style residual:

```text
z = logmap0(x_final, c)
z_res = z + h0
```

## Cross-Curvature Contrastive Learning

Run two HGNN encoders with shared architecture:

```text
view 1: c = 0.01
view 2: c = 1.0
```

Both views start from the same fused features and both pass through HGNN:

```text
x_main = HGNN(expmap0(h0, 0.01), c=0.01)
x_cl   = HGNN(expmap0(h0, 1.0),  c=1.0)
```

Map both outputs back to tangent space:

```text
z_main = logmap0(x_main, 0.01) + h0
z_cl   = logmap0(x_cl, 1.0) + h0
```

Use a shared projection head and InfoNCE:

```text
L_cl = InfoNCE(Projector(z_main), Projector(z_cl))
```

## Classification

Use the main curvature output only:

```text
z_main = logmap0(x_main, 0.01) + h0
logits = ClassifierMLP(z_main)
```

No concat residual is used in the current clean version.

## Total Loss

```text
L = CE(logits_train, labels_train) + lambda_cl * L_cl
```

## Open Confirmation

One phrase needs confirmation:

- You said the four projected modality vectors are "added", then said they are
  concatenated.
- Current interpretation: use `concat`, because 4 x 32 = 128 for Twibot-20 and
  4 x 16 = 64 for Twibot-22.
