---
id: papers-fscod
title: Cooperative LIDAR Object Detection via Feature Sharing in Deep Networks
kind: paper
source: https://arxiv.org/abs/2002.08440
reviewed: '2026-11-13'
status: approved
byline: Ehsan Emad Marvasti, Arash Raftari, Amir Emad Marvasti, Yaser P. Fallah, Rui
  Guo, HongSheng Lu (2020)
aliases:
- FS-COD
- FSCOD
---

## Cooperative LIDAR Object Detection via Feature Sharing in Deep Networks
> level: abstract
> locator: Abstract summary
> contacts: arash, fallah

FS-COD exchanges intermediate neural features between vehicles to improve LiDAR object detection despite limited sensor visibility. Vehicles share partially processed features rather than raw sensor measurements. This intermediate representation balances communication load and local computation. This description does not specify a mechanism that switches between raw-data sharing and final-detection sharing. Experiments on Volony compare cooperative detection with a single-vehicle baseline; the reported improvement is experimental, not a guarantee for arbitrary sensors or localization errors.

## FS-COD architecture and shared representation
> source: https://arxiv.org/html/2002.08440v1
> level: selected full text
> locator: Section II-A, Figure 1 and Table I
> contacts: arash, fallah

FS-COD first rotates LiDAR points into a shared orientation and projects them into a bird's-eye-view image. A convolutional feature extractor produces a feature map. Vehicles transmit these features together with their positioning information. The receiving vehicle translates the received feature map into its own frame, adds it element by element to its local feature map, and passes the combined representation to a convolutional object detector. The number of output channels in the feature extractor controls the amount of feature data transmitted. These are the paper's feature-sharing architecture components.

