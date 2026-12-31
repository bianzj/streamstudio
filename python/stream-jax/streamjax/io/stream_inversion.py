"""Assemble native same-class thermal retrieval windows and diagnostics."""
import jax
import jax.numpy as jnp
import numpy as np

from streamjax.obs.planck import planck


def window_samples(selected, class_codes, window, chunks):
    """Build a host gather for [batch, window², observation] rows using identical raw class codes.
    Positions outside the process window stay masked. A valid centre observation is required.
    """
    height, width = class_codes.shape
    class_codes = class_codes.ravel()
    slots = np.full(class_codes.size, -1, dtype=np.intp)
    slots[selected] = np.arange(selected.size)
    records = None
    for ids, result in chunks:
        if records is None:
            records = jax.tree.map(lambda v: np.empty((len(selected),) + v.shape[1:], dtype=v.dtype), result)
        positions = slots[ids]
        for destination, values in zip(jax.tree.leaves(records), jax.tree.leaves(result), strict=True):
            destination[positions] = values
    dr, dc = np.mgrid[:window, :window].reshape(2, -1) - window // 2

    # 汇集检索窗口的观测行、数值和可用掩码。
    def gather(ids):
        row = ids[:, None] // width + dr
        col = ids[:, None] % width + dc
        inside = (row >= 0) & (row < height) & (col >= 0) & (col < width)
        pixel = np.clip(row, 0, height - 1) * width + np.clip(col, 0, width - 1)
        included = inside & (slots[pixel] >= 0) & (class_codes[pixel] == class_codes[ids, None])
        index = np.where(included, slots[pixel], slots[ids, None])
        rows, values, mask = jax.tree.map(lambda field: field[index], records)
        mask &= included[..., None]
        # A center with no valid observation cannot borrow an adjacent retrieval.
        center = window**2 // 2
        mask &= np.any(mask[:, center, :], axis=-1)[:, None, None]
        return (rows, values, mask)

    return gather


def lst_products(output, cloudy):
    """Pack one pixel's native LST flags, residual RMS, support and effective emissivity."""
    good = output.valid
    usable = output.observations_used > 0
    flags = jnp.where(good, jnp.where(output.converged, 0, 512), jnp.where(output.out_of_range, 4, 8))
    flags = jnp.where(cloudy, 2, jnp.where(usable, flags, 1))
    detail = jnp.asarray((output.residual_rms, output.observations_used, output.effective_emissivity))
    return (jnp.concatenate((flags[None], jnp.where(good, detail, jnp.nan))),)


def lsct_products(output, background, rows, mask, cloudy, settings):
    """Return native QA plus component fractions of emissivity weight and emitted radiance at the first
    valid centre observation.
    """
    fit = output.fit
    stop = jnp.where(fit.converged, 0, jnp.where(fit.stalled, jnp.where(fit.updated, 1024, 2048), 512))
    solved = stop | jnp.where(fit.dfs < 1., 256, 0) | jnp.where(output.out_of_range, 4, 0)
    missing = jnp.any(fit.active_controls & ~jnp.isfinite(background))
    failure = 8 | jnp.where(fit.ill_conditioned, 16, 0) | jnp.where(missing | ~jnp.any(fit.active_controls), 1, 0)
    usable = jnp.any(mask)
    flags = jnp.where(cloudy, 2, jnp.where(~usable, 1, jnp.where(fit.valid, solved, failure)))
    detail = jnp.asarray((output.residual_rms, fit.dfs, fit.observations_used, fit.iterations))
    costs = jnp.asarray((fit.background_cost, fit.cost))
    quality = jnp.concatenate((flags[None], jnp.where(output.valid, detail, jnp.nan), jnp.where(fit.valid, costs, jnp.nan)))
    center = mask.shape[0] // 2
    first = jnp.argmax(mask[center])
    weights = rows.weights[center, first]
    wave = rows.wavelength_nm[center, first]
    valid_t = jnp.isfinite(output.temperature)
    emitted = jnp.where(valid_t, weights * planck(jnp.where(valid_t, output.temperature, 300.), wave, settings=settings), 0.)

    # 仅对有效且总量为正的窗口归一化分量贡献。
    def fractions(values):
        total = jnp.sum(values)
        return jnp.where(output.valid & (total > 0), values / jnp.where(total > 0, total, 1.), jnp.nan)

    return quality, fractions(weights), fractions(emitted)
