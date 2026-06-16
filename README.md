# SimCLR: Self-Supervised Contrastive Representation Learning Engine

A production-grade, vectorized PyTorch implementation of the SimCLR (Simple Framework for Contrastive Learning of Visual Representations) framework. This architecture utilizes self-supervised training setups to map high-dimensional visual representations to lower-dimensional latent spaces without human labels.

## 🚀 Key Engineering Features
* **Vectorized Parallel Pair Processing:** The customized NT-Xent loss function avoids python loops by computing cross-pair cosine similarity matrices purely in PyTorch GPU memory space.
* **Dual-View Ingestion Framework:** Implements on-the-fly random spatial and color-jitter transforms to create stochastic positive pair augmentations during the tensor dataloading cycle.
* **Non-linear Projection Bottleneck:** Features a modern multi-layer MLP projection head to decouple visual feature extraction from contrastive alignment optimization targets.

## 🛠️ System Architecture
```text
      ┌───────────┐
      │ Raw Image │
      └─────┬─────┘
            │
     ┌──────┴──────┐
     ▼             ▼
┌─────────┐   ┌─────────┐
│ View _i │   │ View _j │  (Stochastic Visual Augmentations)
└────┬────┘   └────┬────┘
     ▼             ▼
┌─────────┐   ┌─────────┐
│Encoder f│   │Encoder f│  (ResNet18 Backbone Feature Space)
└────┬────┘   └────┬────┘
     ▼             ▼
┌─────────┐   ┌─────────┐
│ Project │   │ Project │  (Non-linear MLP Head Projection)
└────┬────┘   └────┬────┘
     ▼             ▼
     └──────┬──────┘
            ▼
 ┌──────────────────────┐
 │ NT-Xent Optimization │  (Maximize Positives / Minimize Negatives)
 └──────────────────────┘
