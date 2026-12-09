dotnet publish bindings/NativeRaCoNN -c Release -r $(python - <<'PY'
import platform, sys
sysname=platform.system(); arch=platform.machine().lower()
print({"Windows":"win-x64","Linux":"linux-x64","Darwin":"osx-arm64" if arch in ("arm64","aarch64") else "osx-x64"}[sysname])
PY
)
python -m build
pip install --force-reinstall dist/raconn-*.whl
python - <<'PY'
import numpy as np
from raconn import RaCoNN

points = np.array([[0.0, 0.0], [0.1, 0.0], [10.0, 10.0], [10.1, 10.0]])
labels = RaCoNN((1, 0), min_pts=2, random_seed=7).fit_predict(points)
assert labels[0] == labels[1] and labels[2] == labels[3] and labels[0] != labels[2]
assert np.all(labels >= 0)
automatic = RaCoNN.automatic([1, 2], [0, 1], target_degree=1, min_pts=2, random_seed=7)
assert np.array_equal(automatic.fit_predict(points), labels)
print("raconn wheel smoke test passed")
PY
