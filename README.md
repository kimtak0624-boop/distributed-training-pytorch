# Distributed Training with PyTorch

PyTorch를 활용한 분산 학습 실험 프로젝트입니다. Data Parallelism과 Federated Learning 환경에서의 학습 최적화를 다룹니다.

## Projects

### 1. [Data Parallelism](./data-parallelism/)
CIFAR-10 데이터셋과 CNN 모델을 사용하여 Data Parallelism 기반 분산 학습을 구현하고, 다양한 optimizer(SGD, Momentum, Adam)의 성능을 비교 분석합니다.

- Centralized vs Distributed 학습 비교
- Full-batch Gradient Descent 구현
- Optimizer별 수렴 속도 및 정확도 비교

### 2. [Gradient Compression in Federated Learning](./gradient-compression/)
Federated Learning 환경에서 통신 효율성을 높이기 위한 gradient compression 기법을 구현하고 실험합니다.

- Full gradient transmission vs Top-k Gradient Pruning
- Error Feedback 메커니즘을 통한 정보 손실 보완
- 통신 비용 대비 모델 성능 trade-off 분석

## Tech Stack

- Python, PyTorch
- Data Parallelism, Federated Learning
- Gradient Compression (Top-k Pruning, Error Feedback)
