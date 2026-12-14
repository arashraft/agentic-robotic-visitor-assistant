---
id: papers-convoynext
title: 'ConvoyNext: A Scalable Testbed Platform for Cooperative Autonomous Vehicle
  Systems'
kind: paper
source: https://arxiv.org/abs/2505.17275
reviewed: '2026-10-09'
status: approved
byline: Hossein Maghsoumi, Yaser Fallah (2025)
aliases:
- ConvoyNext
---

## ConvoyNext: A Scalable Testbed Platform for Cooperative Autonomous Vehicle Systems
> level: abstract_and_selected_full_text
> locator: Abstract summary
> contacts: fallah

ConvoyNext is a modular physical testbed for cooperative driving. Experiments use heterogeneous vehicles, curved trajectories and deliberate communication loss to examine convoy behavior. It supports controller and communication experimentation beyond a simulation-only study. This platform is evidence of vehicle-system expertise, not an already validated quadruped navigation package.

## ConvoyNext: communication and control separation
> level: abstract_and_selected_full_text
> locator: Section III
> contacts: fallah

The architecture uses ROS on a companion computer, UDP/IP exchange of basic safety information, and MAVROS for the vehicle interface. Reception filters and transmission policies are separated from downstream controllers. Local coordinate conversion makes received positions usable for path tracking. This separation permits experiments with different communication topologies.

