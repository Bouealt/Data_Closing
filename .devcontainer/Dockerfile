ARG DEBIAN_VERSION 12.9

FROM debian:${DEBIAN_VERSION}
ARG DEBIAN_NAME bookworm
ARG PYTHON_VERSION 3.11
ARG USERNAME=uuser
ARG USER_UID=1000
ARG USER_GID=$USER_UID

LABEL maintainer="Troy Liu <troyliu0105@outlook.com>"

ENV DEBIAN_FRONTEND noninteractive
ENV LANG "en_US.UTF-8"
ENV CC gcc
ENV CXX g++

RUN apt update && apt install --no-install-recommends -y ca-certificates \
    && echo "deb https://mirrors.cqu.edu.cn/debian/ $DEBIAN_NAME main contrib non-free non-free-firmware" > /etc/apt/sources.list \
    && echo "deb https://mirrors.cqu.edu.cn/debian/ $DEBIAN_NAME-updates main contrib non-free non-free-firmware" >> /etc/apt/sources.list \
    && echo "deb https://mirrors.cqu.edu.cn/debian/ $DEBIAN_NAME-backports main contrib non-free non-free-firmware" >> /etc/apt/sources.list \
    && echo "deb https://mirrors.cqu.edu.cn/debian-security $DEBIAN_NAME-security main contrib non-free non-free-firmware" >> /etc/apt/sources.list \
    && apt update \
    && apt install --no-install-recommends -y wget curl gdb gdb-multiarch gcovr git git-lfs build-essential libssl-dev openssl fish locales \
    && echo "en_US.UTF-8 UTF-8" > /etc/locale.gen \
    && echo "zh_CN.UTF-8 UTF-8" >> /etc/locale.gen \
    && echo "zh_CN.GBK GBK" >> /etc/locale.gen \
    && locale-gen && update-locale \
    && apt clean && rm -rf /var/lib/apt/lists/*

# Create the user
RUN groupadd --gid $USER_GID $USERNAME \
    && useradd --uid $USER_UID --gid $USER_GID -m $USERNAME --shell /usr/bin/fish \
    && apt-get update \
    && apt-get install -y sudo \
    && echo $USERNAME ALL=\(root\) NOPASSWD:ALL > /etc/sudoers.d/$USERNAME \
    && chmod 0440 /etc/sudoers.d/$USERNAME \
    && apt clean && rm -rf /var/lib/apt/lists/*

USER $USERNAME

RUN sudo apt update \
    && sudo apt install --no-install-recommends -y libssl-dev zlib1g-dev libbz2-dev libreadline-dev libsqlite3-dev libncursesw5-dev xz-utils tk-dev libxml2-dev libxmlsec1-dev libffi-dev liblzma-dev \
    && cd /tmp && wget https://www.python.org/ftp/python/${PYTHON_VERSION}/Python-${PYTHON_VERSION}.tgz \
    && tar -zxvf Python-${PYTHON_VERSION}.tgz && cd Python-${PYTHON_VERSION} \
    && ./configure --prefix=/usr/local --enable-optimizations \
    && make -j$(nproc) \
    && sudo make install \
    && sudo ln -sf /usr/local/bin/python3 /usr/local/bin/python \
    && sudo ln -sf /usr/local/bin/pip3 /usr/local/bin/pip \
    && sudo rm -rf /tmp/Python-${PYTHON_VERSION}.tgz /tmp/Python-${PYTHON_VERSION} \
    && sudo apt clean && sudo rm -rf /var/lib/apt/lists/*

SHELL ["/usr/bin/fish", "-c"]
