"""JAX forward models and inversion for stream-engine and STREAM.

``registry/modules.md`` maps processes and engine variants to their implementations
and verification levels. Model kernels generally use a static ``variant``
(``hs``, ``fe``, ``ve``, ``st``) and ``settings`` alongside numeric array
inputs. Each entry point defines its supported variants. The default settings
loader provides engine profiles for ``fe``, ``ve``, and ``st``.

Project, geometry and file adapters prepare inputs on the host. The array
kernels define the scope of JIT and differentiation for each entry point.
Enable ``jax_enable_x64`` before creating arrays for double-precision runs.
``streamjax.core.settings`` can be imported without JAX. The sibling ``diffinv``
package provides compatibility names for earlier callers.
"""
