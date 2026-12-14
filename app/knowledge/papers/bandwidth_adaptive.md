---
id: papers-bandwidth-adaptive
title: Bandwidth-Adaptive Feature Sharing for Cooperative LIDAR Object Detection
kind: paper
source: https://arxiv.org/abs/2010.11353
reviewed: '2026-10-09'
status: approved
byline: Ehsan Emad Marvasti, Arash Raftari, Amir Emad Marvasti, Yaser P. Fallah (2020)
---

## Bandwidth-Adaptive Feature Sharing for Cooperative LIDAR Object Detection
> level: abstract_and_selected_full_text
> locator: Abstract summary
> contacts: arash, fallah

AFS-COD extends FS-COD with variable-size transmitted features and improved decentralized alignment. It separates communication compression from the main feature extractor. Volony experiments compare average precision with the earlier feature-sharing method under matched transmission sizes.

## AFS-COD: downsampling alignment
> level: abstract_and_selected_full_text
> locator: Section II-A3, II-A6–7
> contacts: arash, fallah

Section II-A explains that downsampling can make corresponding feature cells cover different world regions. Translation MOD-Alignment pads the BEV input according to its global pixel coordinates modulo the downsampling factor. Features are then decoded, translated into the ego frame and summed. This addresses grid alignment; it does not eliminate arbitrary pose errors.

## AFS-COD: variable channel compression
> level: abstract_and_selected_full_text
> locator: Section II-A5, II-B, III-C
> contacts: arash, fallah

A bank of encoder/decoder pairs compresses shared features to different channel counts. The receiver restores the common feature dimension before fusion. Training randomly selects a pair for each batch. Experiments use CARLA-generated Volony data and average precision at IoU 0.7.

