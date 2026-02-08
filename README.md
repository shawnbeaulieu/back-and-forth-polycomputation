# Back-and-forth polycomputation

This repository contains the code used for experiments associated with a paper currently **under review** at SIGKDD 2026.

## Overview

This project explores a learning framework in which **forward propagation, backward propagation, and parameter updates occur simultaneously** within a single physical system, rather than as separate sequential phases. Learning emerges from **local, immediate parameter changes** driven by error-related forces, without requiring global information or access to neighboring component states.

The approach is demonstrated in simulation using a **mechanical computer** that can be reconfigured to perform different functions by applying mechanical forces proportional to its error with respect to a target function.

## Abstract

> Contrastive learning methods approximate backpropagation of error for a broad class of physical systems without the use of global information for calculating gradients. This requires the strict separation of learning and inference into distinct phases, and the application of predetermined rules for updating system parameters. We relax these constraints and introduce a system in which the forward propagation of inputs and the backward propagation of error occur at the same time using the same parts, leading to the minimization of error when system parameters are transformed according to an AI-designed response. Parameter updates are immediate changes in component properties as a reaction to local conditions, and do not require access to the states of neighboring components. All three processes (forward, backward, update), which normally occur in sequence, are executed in parallel within a single device. This is achieved in simulation using a mechanical computer that can be reconfigured to satisfy different functions by subjecting it to mechanical forces that are proportional to its error with respect to a target function. Such error minimizing materials may, in the future, only need to be designed once, after which new behaviors can be realized through training.

## Requirements

- **Python 3.10.16**

No other Python versions are officially supported.

## Usage

Code is currently configured for the [NAND, AND] pair of logic gates. Adjust which pairs to evolve for inside of simulate.py
Run the main evolutionary process with:

```bash
python evolveAfpo.py <seed>
