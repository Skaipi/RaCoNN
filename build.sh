#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

dotnet msbuild bindings/native/NativeRaCoNN.csproj -restore -t:SharpBindPackage \
    -p:Configuration=Release "-p:SharpBindPythonExecutable=${PYTHON:-python}" "$@"
