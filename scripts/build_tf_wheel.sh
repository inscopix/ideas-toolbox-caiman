# documents how to build tensorflow wheel in docker container for this toolbox
# tensorflow wheel needs to be built from source in order to disable avx usage
# avx instructions are not available on apple silicon but the wheels on pypi are built
# expecting linux platforms support avx

docker run --rm -it -v $(pwd)/wheelhouse:/wheelhouse tensorflow/tensorflow:devel bash

python --version
bazel version
gcc --version

git clone https://github.com/tensorflow/tensorflow.git
cd tensorflow
git checkout v2.19.1

curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc

uv venv --python 3.12
uv pip install "setuptools<76" wheel "numpy==1.26.4" "cython<3.1" "requests>=2.31.0"
source .venv/bin/activate

export PYTHON_BIN_PATH=$(which python)
export USE_DEFAULT_PYTHON_LIB_PATH=1
export TF_NEED_CUDA=0
export TF_NEED_ROCM=0
export TF_ENABLE_XLA=0
export TF_SET_ANDROID_WORKSPACE=0
export TF_NEED_CLANG=1
export CLANG_COMPILER_PATH=/usr/bin/clang-18
export CC_OPT_FLAGS="-march=x86-64 -mno-avx -mno-avx2 -mno-avx512f -mno-fma"
yes "" | ./configure

apt-get update
apt-get install -y clang-18 lld-18 patchelf

bazel build   --jobs=2   --local_ram_resources=4096   --config=opt   --define=tflite_with_xnnpack=false   --copt=-mno-avx   --copt=-mno-avx2   --copt=-mno-avx512f   --copt=-mno-fma   --host_copt=-mno-avx   --host_copt=-mno-avx2   --host_copt=-mno-avx512f   --host_copt=-mno-fma --subcommands --verbose_failures --copt=-Wno-gnu-offsetof-extensions --copt=-Wno-error=gnu-offsetof-extensions --cxxopt=-Wno-gnu-offsetof-extensions   //tensorflow/tools/pip_package:wheel

cp bazel-bin/tensorflow/tools/pip_package/wheel_house/*.whl /wheelhouse
