#!/usr/bin/env bash

# 获取当前 run.sh 的路径
SCRIPT_ROOT=$(dirname "$(readlink -f "$0")")
LD_HOME=$SCRIPT_ROOT/../glibc2.27
$LD_HOME/lib/ld-2.27.so --library-path $LD_HOME/lib ${SCRIPT_ROOT}/avcore_tool -e -i $1 -o $2 2>&1