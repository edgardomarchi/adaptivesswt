# AGENTS.md: instrucciones para agentes de código en adaptivesswt

Este archivo es la referencia para cualquier agente (Claude Code, Codex u otro) que trabaje en este repo. Si algo de acá contradice el pedido de la tarea, preguntá antes de actuar.

## Qué es

`adaptivesswt` implementa la Adaptive Synchrosqueezing Transform (ASST) y su versión por batches (B-ASST), publicada en:

> E. Marchi, M. Cervetto, C. Galarza, "Adaptive synchrosqueezing wavelet transform for real-time applications", *Digital Signal Processing* 140 (2023) 104133. doi:10.1016/j.dsp.2023.104133

El paquete se reescribe por fases: primero se corrige la base numérica en Python y después el núcleo se pasa a Rust (PyO3) con kernels de hardware en SystemVerilog. Python sigue siendo la API pública.

## Reglas generales

1. **El algoritmo y el lenguaje nunca cambian en el mismo paso.** Un PR que porta código a Rust no cambia resultados numéricos, y un PR que cambia el algoritmo no cambia de lenguaje.
2. **Cada tarea pertenece a una fase** (ver abajo). No hagas trabajo de otra fase aunque lo veas fácil: anotalo en la descripción del PR.
3. **Todo cambio numérico se justifica con una medición** (tabla de MSE, test analítico o benchmark) incluida en el PR.
4. **Desde la fase 2, los tests no comparan contra las salidas de PyWavelets.** Se comparan contra resultados analíticos (por ejemplo, la CWT de un tono puro) o contra la versión de referencia fijada por tag.
5. **No inventes resultados.** Si un número no se pudo reproducir, decilo en el PR con el comando y el entorno que usaste.

## Git

- **Los commits y los PR no llevan ninguna atribución al agente ni a la herramienta.** Nada de `Co-Authored-By`, `Generated with ...`, enlaces a sesiones ni firmas similares, ni en el mensaje del commit, ni en el cuerpo del PR, ni en los comentarios.
- Todo lo que queda en el repo o en GitHub va en inglés: mensajes de commit (en imperativo y cortos, por ejemplo, `Merge opencl into main`, `Add reference MSE table test`), título y cuerpo de los PR, comentarios y docstrings, mensajes de error y documentación.
- Trabajá en una rama propia, con el nombre prefijado según el tipo de cambio (`feat/`, `fix/`, `chore/`, `docs/`, `test/`, `refactor/`; por ejemplo, `feat/guard-bins`), nunca `claude/` ni el nombre de la herramienta, y abrí un PR hacia `main`. **No hagas push a `main`, no crees tags, no borres ramas ni reescribas historia publicada** sin aprobación explícita de Edgardo.
- No commitees datos grandes (`dataset/`, `dataset.zip`), logs (`*.log`), `.venv/` ni `.cache/`.

## Entorno de referencia

- Python 3.12 (`.python-version`), dependencias según `uv.lock` (numpy 1.26.4, PyWavelets 1.7.0, numba 0.60.0, llvmlite 0.43.0, scipy 1.14.1), fijadas en `[tool.uv] constraint-dependencies` de `pyproject.toml`.
- Entorno: `uv sync --locked --extra plot`. Tests: `MPLBACKEND=Agg uv run pytest`. Lint: `uv run ruff check .`. `make help` lista el resto.
- Los resultados numéricos dependen de las versiones de numpy y PyWavelets: con numpy 2.x y PyWavelets 1.8 la tabla de MSE cambia. No actualices esas dependencias sin una tarea que lo pida.
- Para correr scripts sin pantalla, usá `MPLBACKEND=Agg`.

## Estructura

- `adaptivesswt/sswt.py`: CWT (vía `pywt.cwt`) y synchrosqueezing.
- `adaptivesswt/sswtnb.py` y `adaptivesswt/sswtcl.py`: kernels de agregación en Numba y en OpenCL. El backend se elige con `adaptivesswt/backend.json`.
- `adaptivesswt/adaptivesswt.py`: lazo adaptativo (ITL/OTL, reparto proporcional o por umbral) y variantes por batches. Después del reparto, `_guard` agrega bins de guarda: cada banda vacía vecina (`i±1`, según el `occupied` calculado una sola vez) de una banda ocupada recibe una wavelet, que se le quita a la banda con más wavelets (`argmax`, primer índice en empates) solo si tiene más de una; K se conserva. El parámetro `guard` de `adaptive_sswt` y de las variantes por batches vale `None` por defecto (guarda en ITL, sin guarda en OTL); `True`/`False` la fuerzan.
- `adaptivesswt/configuration.py`: `Configuration` (min_freq, max_freq, num_freqs, ts, wcf, wbw, wavelet_bounds, threshold, pad).
- `scripts/mse_for_synthetic_signals.py`: tabla de MSE sobre 5 señales sintéticas (`docs/latex/`).

## Fases del plan

Cada fase tiene un criterio de salida verificable. El prompt de cada tarea dice en qué fase estás.

1. **Congelar.** Unir `opencl` en `main` sin cambiar el algoritmo. Salida: tag `v0.4-pywt` con una tabla de MSE de referencia reproducible.
2. **Ordenar el repo.** CI, tests analíticos (tono puro), tabla de MSE con tolerancias, casos límite (componentes fuera de la grilla o sobre el borde) y benchmark. Salida: CI en verde.
3. **Algoritmo en Python.** CWT analítica en frecuencia (exacta, sin PyWavelets) y bins de guarda en el reparto de wavelets. Salida: tag `v0.5`, que pasa a ser la referencia de paridad.
4. **Crate de la CWT en Rust.** Build con maturin y wheels en CI. Salida: paridad hasta 1e-12 con la v0.5.
5. **Kernel en Rust.** Remapeo, dispersión y energía por bin. Salida: contrato del kernel fijado.
6. **Motor de batches en Rust.** Hilos en lugar de `threading`. Salida: mismos resultados y benchmark.
7. **Lazo adaptativo.** Queda en Python mientras se investigan las reglas y pasa a Rust cuando se estabilice. Salida: Python queda como wrapper.

## Problemas conocidos (no los arregles fuera de su fase)

- Los tests `xfail(strict=True)` de `tests/test_analytic_tone.py` y `tests/test_edges.py` documentan lo que falla en la v0.4 (tono en `min_freq`/`max_freq`, componente perdida en ITL, `num_freqs=1`). El error de la CWT de PyWavelets y la entrada `float32` se arreglaron en la fase 3a (`adaptivesswt/cwt.py`, `cwt='analytic'` por defecto; `cwt='pywt'` conserva la v0.4). Cuando una fase lo arregle, el test pasa a XPASS y hay que sacar la marca en ese PR.
- La Tabla 2 del paper (K=12) no se reproduce con el código actual; solo coincide la columna CWT. La tabla de `docs/latex/mse_table_signal.tex` (K=16) se reproduce en CWT, SST y las columnas ITL con `threshold=1/10`, pero no en las columnas OTL.
- `__setBackend` guarda `backend.json` dentro del paquete instalado (escribe en site-packages). Propuesta pendiente, sin fase asignada.
- La API pública no sigue PEP 8 (`maxIters`, `thrsh`, `adaptive_sswt_overlapAndAdd`). Renombrarla cambia la interfaz: propuesta pendiente, sin fase asignada.
- El código no pasa las reglas de docstrings (`D`) de ruff.
