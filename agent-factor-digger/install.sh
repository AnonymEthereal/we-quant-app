#!/bin/bash
# 安装脚本 - 英伟达股价预测项目
# 使用方法: bash install.sh

set -e  # 遇到错误时退出

echo "================================================"
echo "英伟达股价预测 - 环境安装脚本"
echo "================================================"

# 检查 Python 版本
echo ""
echo "1. 检查 Python 版本..."
python_version=$(python --version 2>&1 | awk '{print $2}')
echo "   当前 Python 版本: $python_version"

# 检查是否在虚拟环境中
if [[ "$VIRTUAL_ENV" != "" ]] || [[ "$CONDA_DEFAULT_ENV" != "" ]]; then
    echo "   ✓ 已在虚拟环境中"
else
    echo "   ⚠️  警告: 建议在虚拟环境中安装"
    echo "   创建环境: conda create -n nvidia-factor python=3.10"
    echo "   激活环境: conda activate nvidia-factor"
    read -p "   是否继续? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# 更新 pip
echo ""
echo "2. 更新 pip..."
pip install --upgrade pip

# 安装核心依赖
echo ""
echo "3. 安装核心依赖..."
echo "   - rdagent"
pip install rdagent>=0.8.0

# 安装数据处理库
echo ""
echo "4. 安装数据处理库..."
pip install pandas numpy yfinance

# 安装机器学习库
echo ""
echo "5. 安装机器学习库..."
pip install scikit-learn xgboost lightgbm

# 安装可视化库
echo ""
echo "6. 安装可视化库..."
pip install matplotlib seaborn plotly

# 安装开发工具
echo ""
echo "7. 安装开发工具..."
pip install jupyter ipython python-dotenv tqdm

# 安装可选依赖（深度学习）
echo ""
read -p "是否安装深度学习库 (TensorFlow/PyTorch)? 这会占用较大空间 (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "   安装 TensorFlow..."
    pip install tensorflow>=2.13.0
    echo "   安装 PyTorch..."
    pip install torch>=2.0.0
fi

# 验证安装
echo ""
echo "================================================"
echo "8. 验证安装..."
echo "================================================"

python << EOF
import sys

packages = {
    'rdagent': 'rdagent',
    'pandas': 'pandas',
    'numpy': 'numpy',
    'sklearn': 'scikit-learn',
    'yfinance': 'yfinance',
    'matplotlib': 'matplotlib',
}

print("\n检查已安装的包:")
failed = []

for module, package in packages.items():
    try:
        __import__(module)
        print(f"   ✓ {package}")
    except ImportError:
        print(f"   ✗ {package} - 安装失败")
        failed.append(package)

if failed:
    print(f"\n⚠️  以下包安装失败: {', '.join(failed)}")
    print("请手动安装: pip install " + ' '.join(failed))
    sys.exit(1)
else:
    print("\n✓ 所有核心包安装成功！")
EOF

# 检查 Docker
echo ""
echo "9. 检查 Docker..."
if command -v docker &> /dev/null; then
    echo "   ✓ Docker 已安装"
    if docker ps &> /dev/null; then
        echo "   ✓ Docker 可正常运行"
    else
        echo "   ⚠️  Docker 需要 sudo 权限"
        echo "   解决方法:"
        echo "   sudo usermod -aG docker $USER"
        echo "   newgrp docker"
    fi
else
    echo "   ✗ Docker 未安装"
    echo "   请参考: https://docs.docker.com/engine/install/"
fi

# 创建必要目录
echo ""
echo "10. 创建项目目录..."
mkdir -p nvidia_data
mkdir -p data
mkdir -p log
mkdir -p models
mkdir -p analysis
echo "   ✓ 目录创建完成"

# 检查 .env 文件
echo ""
echo "11. 检查配置文件..."
if [ ! -f .env ]; then
    if [ -f .env.example ]; then
        echo "   创建 .env 文件..."
        cp .env.example .env
        echo "   ⚠️  请编辑 .env 文件，填入你的 API 密钥"
        echo "   nano .env  或  vim .env"
    else
        echo "   ⚠️  未找到 .env.example 文件"
    fi
else
    echo "   ✓ .env 文件已存在"
fi

# 完成
echo ""
echo "================================================"
echo "✓ 安装完成！"
echo "================================================"
echo ""
echo "下一步:"
echo "1. 配置 API 密钥:"
echo "   编辑 .env 文件，填入你的 OpenAI API Key"
echo ""
echo "2. 下载数据:"
echo "   python prepare_nvidia_data.py"
echo ""
echo "3. 测试因子:"
echo "   python custom_factors.py"
echo ""
echo "4. 运行 AI 因子挖掘:"
echo "   rdagent fin_factor"
echo ""
echo "遇到问题? 查看 nvidia_factor_guide.md"
echo ""
