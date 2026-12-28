#!/usr/bin/env bash

set -euo pipefail

# 获取项目根目录
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cd "$PROJECT_ROOT"

# 创建原始数据目录
mkdir -p raw/{0_no_cup,1_cup}

# 创建训练、验证和测试目录
mkdir -p data/{train,val,test}/{0_no_cup,1_cup}

# 创建模型及输出目录
mkdir -p checkpoints
mkdir -p outputs/misclassified
mkdir -p samples

echo "项目目录初始化完成。"
