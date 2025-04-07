#!/usr/bin/env bash

# 获取当前 run.sh 的路径
SCRIPT_ROOT=$(dirname "$(readlink -f "$0")")
LD_HOME=$SCRIPT_ROOT/../glibc2.27

# 修复独立 glibc 环境的语言问题
export LOCPATH=$LD_HOME/lib/locale:$LD_HOME/share/i18n/locales
export GCONV_PATH=$LD_HOME/lib/gconv
export I18NPATH=$LD_HOME/share/i18n
export LANG=en_US.UTF-8

$LD_HOME/lib/ld-2.27.so --library-path $LD_HOME/lib ${SCRIPT_ROOT}/avcore_tool -e -i $1 -o $2 2>&1