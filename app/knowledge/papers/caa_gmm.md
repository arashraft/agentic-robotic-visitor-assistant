---
id: papers-caa-gmm
title: Context-aware Attention-based Gaussian Mixture Models for Vehicular Trajectory
  Prediction
kind: paper
source: https://arxiv.org/abs/2610.09174
reviewed: '2026-10-09'
status: approved
byline: Arash Raftari, Babak Ebrahimi Soorchaei, Yaser P. Fallah (2026)
aliases:
- CAA-GMM
- CAAGMM
---

## Context-aware Attention-based Gaussian Mixture Models for Vehicular Trajectory Prediction
> level: abstract_and_selected_full_text
> locator: Abstract summary
> contacts: arash, fallah

CAA-GMM combines probabilistic motion modes with scene and interaction attention. It forecasts multiple plausible trajectories using rasterized context and motion history. Evaluations on nuScenes and Argoverse 2 include communication and observation loss. The attention-free CA-GMM serves as an ablation; benchmark performance is not evidence of a deployment-wide safety guarantee.

Limits of this source: Unpublished results, deployment latency on this Jetson, complete training recipe.

## CAA-GMM: attention and decoder
> level: abstract_and_selected_full_text
> locator: Sections II-B and II-C
> contacts: arash, fallah

The mode encoder relates Gaussian modes through self-attention and connects them to BEV features through cross-attention. The interaction decoder attends to neighboring agents using type-specific projections and masks. A residual regressor refines Bayesian trajectory estimates. Removing these two attention modules gives the CA-GMM ablation.

Limits of this source: Unpublished results, deployment latency on this Jetson, complete training recipe.

## CAA-GMM: reported AV2 results
> level: abstract_and_selected_full_text
> locator: Section III, Table II and Eq. 13
> contacts: arash, fallah

Table II reports Argoverse 2 validation minADE6 of 0.75, minFDE6 of 1.39, and MR6 of 0.18 for CAA-GMM. These are six-candidate metrics. minADE measures average trajectory displacement; minFDE measures endpoint displacement, choosing the best candidate. Benchmark evaluation uses five seconds of history; the loss ablation uses three, with a six-second forecast horizon.

Limits of this source: Unpublished results, deployment latency on this Jetson, complete training recipe.

