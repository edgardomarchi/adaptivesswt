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

- `adaptivesswt/cwt.py`: `analytic_cwt`, CWT analítica en frecuencia para `cmorB-C` (sin PyWavelets). Es la CWT por defecto desde la v0.5.
- `adaptivesswt/sswt.py`: `sswt` y synchrosqueezing. `cwt='analytic'` (default, Rust CWT via `rust_cwt`), `cwt='analytic_numpy'` (`analytic_cwt`, the NumPy reference implementation) or `cwt='pywt'` (`pywt.cwt`, the v0.4 path, still the frozen reference).
- `adaptivesswt/sswtnb.py` y `adaptivesswt/sswtcl.py`: kernels de agregación en Numba y en OpenCL. El backend se elige con `adaptivesswt/backend.json`.
- `adaptivesswt/adaptivesswt.py`: lazo adaptativo (ITL/OTL, reparto proporcional o por umbral) y variantes por batches. Después del reparto, `_guard` agrega bins de guarda: cada banda vacía vecina (`i±1`, según el `occupied` calculado una sola vez) de una banda ocupada recibe una wavelet, que se le quita a la banda con más wavelets (`argmax`, primer índice en empates) solo si tiene más de una; K se conserva. El parámetro `guard` de `adaptive_sswt` y de las variantes por batches vale `None` por defecto (guarda en ITL, sin guarda en OTL); `True`/`False` la fuerzan.
- `adaptivesswt/configuration.py`: `Configuration` (min_freq, max_freq, num_freqs, ts, wcf, wbw, wavelet_bounds, threshold, pad).
- `scripts/mse_for_synthetic_signals.py`: tabla de MSE sobre 5 señales sintéticas (`docs/latex/`).
- `scripts/reference_mse_table.py`: tablas de referencia `tests/data/mse_v0.4.json` (`cwt='pywt'`, `guard=False`) y `tests/data/mse_v0.5.json` (NumPy analytic CWT, `cwt='analytic_numpy'`, default guard); `tests/test_reference_table.py` compares both at 1e-12, and also v0.5 computed with the Rust CWT (`v0.5-rust`, `atol=5e-4` in the 4 Sine ITL cells). `mse_analytic_noguard.json` es informativa.
- `scripts/cwt_parity_vectors.py` y `tests/data/cwt_v0.5.npz`: vectores de paridad de `analytic_cwt` para la fase 4 (`tests/test_cwt_parity.py`, 1e-12).
- `crates/fdcwt/`: CWT analítica en Rust (crate independiente, publicable, sin PyO3). `crates/asst-py/`: binding PyO3 que se compila como `adaptivesswt._core` (backend maturin, ver `[tool.maturin]`); stubs en `adaptivesswt/_core.pyi`. `tests/test_rust_cwt.py` compara `_core.cwt` con `cwt_v0.5.npz` a 1e-12. Rust: `cargo fmt`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test -p fdcwt`; toolchain fijado en `rust-toolchain.toml`.
- `scripts/release_figures.py`: figuras de `docs/img/v0.5/`. Documentación de la versión: `docs/changes_v0.5.md`, `docs/REPRODUCIBILITY.md`, `CHANGELOG.md`.

## Fases del plan

Cada fase tiene un criterio de salida verificable. El prompt de cada tarea dice en qué fase estás.

1. **Congelar.** Unir `opencl` en `main` sin cambiar el algoritmo. Salida: tag `v0.4-pywt` con una tabla de MSE de referencia reproducible.
2. **Ordenar el repo.** CI, tests analíticos (tono puro), tabla de MSE con tolerancias, casos límite (componentes fuera de la grilla o sobre el borde) y benchmark. Salida: CI en verde.
3. **Algoritmo en Python.** CWT analítica en frecuencia (exacta, sin PyWavelets) y bins de guarda en el reparto de wavelets. Salida: tag `v0.5`, que pasa a ser la referencia de paridad. **Cerrada** al mergear el PR de la 3c (3a CWT analítica, 3b bins de guarda, 3c referencia y release); el tag `v0.5` lo crea Edgardo.
4. **Crate de la CWT en Rust.** Build con maturin y wheels en CI. Salida: paridad hasta 1e-12 con la v0.5.
5. **Kernel en Rust.** Remapeo, dispersión y energía por bin. Salida: contrato del kernel fijado.
6. **Motor de batches en Rust.** Hilos en lugar de `threading`. Salida: mismos resultados y benchmark.
7. **Lazo adaptativo.** Queda en Python mientras se investigan las reglas y pasa a Rust cuando se estabilice. Salida: Python queda como wrapper.

## Problemas conocidos (no los arregles fuera de su fase)

- Los tests `xfail(strict=True)` documentan lo que falla en la v0.5: `test_tone_at_min_and_max_freq` (tono en `min_freq`/`max_freq`: los bordes de la grilla no llegan a esos límites), `test_one_frequency_not_empty` (`num_freqs=1`) y `test_dual_sine_itl_keeps_both_components`. Cuando una fase lo arregle, el test pasa a XPASS y hay que sacar la marca en ese PR.
- En el seno doble con ITL el tono de 40 Hz se queda con 2,7 % de la energía (el de 30 Hz, 97,3 %), por los pesos `a^-3/2·Δa` de la agregación del SST en el borde de un hueco de la grilla (`getDeltaScales`; hallazgo del PR #7). Es el candidato a estudiar antes que el ancho de la guarda en Hz, que sigue siendo una decisión abierta (hoy la guarda se mide en bandas).
- `reconstruct` devuelve el tono en cuadratura y con amplitud ≈0,89, porque `c_psi` es casi imaginario puro (0,24j). Medido en el PR #5 con las dos CWT; afecta la cola cuando `pad != 0`.
- La tabla de MSE v0.5 depende de la CPU en cuatro celdas (Sine con ITL): con las rutas AVX-512 de NumPy la CWT cambia en ~1e-15 relativo y el lazo con guarda cambia el argmax en algunos instantes (diferencias de hasta 2e-5). `test_reference_table` las compara a `atol=1e-4` y el resto a 1e-12; detalle en `docs/REPRODUCIBILITY.md`. Los vectores de paridad de la CWT (`cwt_v0.5.npz`) sí son exactos en todas las máquinas.
- La entrada `float32` sigue fallando con `cwt='pywt'`: solo la CWT analítica promueve a `complex128`.
- La Tabla 2 del paper (K=12) no se reproduce con el código de la v0.4; solo coincide la columna CWT. La tabla de `docs/latex/mse_table_signal.tex` (K=16) se reproduce en CWT, SST y las columnas ITL con `threshold=1/10`, pero no en las columnas OTL (verificado con la v0.4, no repetido con la v0.5, que cambia la CWT y agrega la guarda).
- `__setBackend` guarda `backend.json` dentro del paquete instalado (escribe en site-packages). Propuesta pendiente, sin fase asignada.
- La API pública no sigue PEP 8 (`maxIters`, `thrsh`, `adaptive_sswt_overlapAndAdd`). Renombrarla cambia la interfaz: propuesta pendiente, sin fase asignada.
- El código no pasa las reglas de docstrings (`D`) de ruff.
