"""Thermal raster assimilation inputs and native product band layout."""
import numpy as np
import jax
import jax.numpy as jnp

from streamjax.core.settings import default_settings
from streamjax.inv.stream import assimilation_prior
from streamjax.io.stream_raster import input_path, read_bands, read_field

COMPONENT_NAMES = ("sunlit soil", "shaded soil", "sunlit leaf", "shaded leaf")
CONTROL_NAMES = ("soil moisture", "Vcmax25", "LAI")
CONTROL_UNITS = ("m3 m-3", "umol m-2 s-1", "m2 m-2")
DEFAULT_ADOPT_REJECT_BITS = 20


def read_assimilation(project, config, thermal_count, optical_count, geometry):
    """Read host arrays in (row, column, observation) order, starting with primary thermal, additional
    views, then reflectance.
    An optional covariance raster supplies only the primary thermal block, stored in band order.
    """
    kind = config.get("observation", "none")
    if kind not in ("components", "lst", "brightness") or not config.get("data"):
        raise ValueError("assimilation requires thermal observations and a data raster")
    extra_views = config.get("views") or ()
    if len(extra_views) > 16 or (extra_views and kind != "brightness"):
        raise ValueError("only brightness assimilation supports up to 16 additional views")
    if config.get("optical") and not optical_count:
        raise ValueError("reflectance observations require optical bands")
    if config.get("uncertainty") and config.get("covariance"):
        raise ValueError("supply observation uncertainty or covariance")
    expected = "canopy" if kind == "brightness" else "surface"
    if config.get("observationLevel", expected) != expected:
        raise ValueError(f"{kind} observations require the {expected} level")
    if set(config.get("sourceIds", ())) & set(config.get("priorSourceIds", ())):
        raise ValueError("assimilation observations and the prior must have distinct sources")
    bits = config.get("rejectQaBits", 895)
    if not isinstance(bits, int) or not 0 <= bits <= 65535:
        raise ValueError("rejectQaBits must be a uint16 mask")
    adopt_bits = config.get("adoptRejectBits", DEFAULT_ADOPT_REJECT_BITS)
    if type(adopt_bits) not in (int, float) or not 0 <= adopt_bits <= 65535 or int(adopt_bits) != adopt_bits:
        raise ValueError("adoptRejectBits must be a uint16 mask")
    # 2026-12-08 参数统一：缺省值取 defaults.toml [st.param.assimilation]（单一定义；数值不变：lst 1 K、brightness 0.5 K、
    # components 2 K、reflectance 0.02、LST 代表波长 10.5 µm）
    p = default_settings("st").section("param.assimilation")
    if not 3 <= config.get("lstWavelengthUm", p["lst_wavelength_nm"] / 1000.0) <= 25:
        raise ValueError("assimilation LST wavelength must be 3–25 µm")
    count = 4 if kind == "components" else 1 if kind == "lst" else thermal_count
    if not count:
        raise ValueError("brightness assimilation needs thermal bands")
    fields = {"components": ("sigmaComponentK", p["sigma_component"]), "brightness": ("sigmaBrightnessK", p["sigma_brightness"]),
              "lst": ("sigmaLstK", p["sigma_lst"])}
    key, default = fields[kind]
    sigma = float(config.get(key, default))
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError(f"{key} must be positive")
    # 相对工程目录定位观测文件，并对齐参考网格读取波段。
    def bands(path, label, **opts):
        return read_bands(input_path(path, project.path.parent), project.grid, label, **opts)

    # 把观测、误差与质量标记整理为同形数组。
    def rows(path, error, quality, n, default):
        data = bands(path, "assimilation observations", bands=range(1, n + 1))
        # 将共享误差或质量标志广播到观测形状。
        def shared(field, fallback):
            if not field:
                return np.full_like(data, fallback)
            array = bands(field, "assimilation errors/QA")
            if array.shape[-1] not in (1, n):
                raise ValueError(f"assimilation errors/QA require one or {n} bands")
            return np.broadcast_to(array, data.shape)
        return data, shared(error, default), shared(quality, 0)

    blocks = [rows(config["data"], config.get("uncertainty"), config.get("qa"), count, sigma)]
    zenith = [geometry[2]]
    azimuth = [geometry[3]]
    used = {input_path(config["data"], project.path.parent).resolve()}
    for view in extra_views:
        path = input_path(view["data"], project.path.parent).resolve()
        if path in used or any(path.samefile(previous) for previous in used):
            raise ValueError("a brightness file cannot be counted in multiple views")
        used.add(path)
        blocks.append(rows(path, view.get("uncertainty"), view.get("qa"), count, sigma))
        for name, target in (("vza", zenith), ("vaa", azimuth)):
            target.append(read_field(view[name], project.grid, project.path.parent, name))
    if config.get("optical"):
        sigma_r = config.get("sigmaReflectance", p["sigma_reflectance"])
        if not np.isfinite(sigma_r) or sigma_r <= 0:
            raise ValueError("sigmaReflectance must be positive")
        blocks.append(rows(config["optical"], config.get("opticalUncertainty"), config.get("opticalQa"), optical_count, sigma_r))
    y, sigmas, quality = (np.concatenate(group, axis=-1) for group in zip(*blocks))
    if config.get("covariance"):
        cov = bands(config["covariance"], "covariance", count=count**2)
    else:
        cov = np.empty(project.grid.shape + (0,))
    return y, sigmas, quality, cov, np.stack(zenith, axis=-1), np.stack(azimuth, axis=-1)

def allocate_products(allocate, eb, optical, *, joint=False):
    """Allocate named assimilation rasters with mode-specific bands and units."""
    qa = ("QA flags", "mean O-B thermal", "mean O-A thermal", "RMS O-A thermal", "DFS",
          "observations used", "iterations", "background cost", "analysis cost", "RMS O-B thermal",
          "controls with analysis sigma < 0.9 background sigma", "analysis adopted (1 yes, 0 kept background)")
    outputs = [allocate("background_components", COMPONENT_NAMES, "K"), allocate("analysis_components", COMPONENT_NAMES, "K"),
               allocate("analysis_uncertainty", COMPONENT_NAMES + CONTROL_NAMES, ("K",)*4 + CONTROL_UNITS),
               allocate("analysis_qa", qa, ("1","K","K","K","1","1","1","1","1","K","1","1"))]
    if eb or optical:
        outputs.extend((allocate("background_controls", CONTROL_NAMES, CONTROL_UNITS),
                        allocate("analysis_controls", CONTROL_NAMES, CONTROL_UNITS)))
    if eb:
        outputs.append(allocate("analysis_fluxes", ("net radiation", "sensible", "latent", "ground"), "W m-2"))
    if joint:
        outputs.append(allocate("analysis_joint", ("LAI",) + COMPONENT_NAMES + CONTROL_NAMES[:2],
                                (CONTROL_UNITS[2],) + ("K",)*4 + CONTROL_UNITS[:2]))
    return outputs


def analysis_products(operator, analysis, prior, bg_temperature, y, valid_input, *, eb, settings,
                      state=None, optical_count=0, surface_controls=None, adopt_reject_bits=DEFAULT_ADOPT_REJECT_BITS,
                      joint=False):
    """Build one pixel’s native output bands. For EB, propagate fitted control covariance to four
    temperatures
    with the overpass temperature Jacobian, in K per physical control unit.
    """
    fit = analysis.fit
    valid = valid_input & fit.valid
    out_of_range = analysis.out_of_range
    prior_variance = jnp.diag(assimilation_prior(operator, prior, settings=settings).covariance)
    variance = jnp.maximum(jnp.diag(fit.covariance), 0.)
    if eb:
        temperature = state.temperature
        lo, hi = (settings[f"param.inversion.temperature_valid_{bound}"] for bound in ("min", "max"))
        out_of_range |= jnp.any(jnp.isfinite(state.temperature) & ((state.temperature < lo) | (state.temperature > hi)))
        jac_dtype = jnp.result_type(temperature, fit.analysis)
        g = jax.lax.cond(
            valid,
            lambda x: jax.jacrev(lambda u: operator.predict_state(u).temperature)(x).astype(jac_dtype),
            lambda x: jnp.full((temperature.shape[0], x.size), jnp.nan, dtype=jac_dtype),
            fit.analysis,
        )
        sd = jnp.sqrt(jnp.maximum(jnp.einsum("ij,jk,ik->i", g, fit.covariance, g), 0.))
        control_sd = jnp.where(fit.active_controls, jnp.sqrt(variance), jnp.nan)
    else:
        temperature = fit.analysis[:4]
        sd = jnp.sqrt(jnp.where(fit.active_controls[:4], variance[:4], prior_variance[:4]))
        control_sd = jnp.full((3,), jnp.nan)
        if optical_count:
            control_sd = control_sd.at[2].set(jnp.where(fit.active_controls[-1], jnp.sqrt(variance[-1]), jnp.nan))
    sd = jnp.where(jnp.isfinite(temperature), sd, jnp.nan)
    stop = jnp.where(fit.converged, 0, jnp.where(fit.stalled, jnp.where(fit.updated,1024,2048),512))
    no_obs = (fit.observations_used == 0) | ~jnp.any(fit.active_controls)
    failed = jnp.where(no_obs, 4097, 8 | jnp.where(fit.ill_conditioned,16,0))
    flag = jnp.where(valid_input, jnp.where(fit.valid, stop | jnp.where(analysis.low_support,256,0)
                                            | jnp.where(out_of_range,4,0)
                                            | jnp.where(fit.ill_conditioned,16,0), failed), 1)
    adopted = valid & ((flag & adopt_reject_bits) == 0)
    temperature = jnp.where(adopted, temperature, bg_temperature)
    used = jnp.isfinite(fit.residual) & (jnp.arange(y.size) < y.size - optical_count)
    n_thermal = jnp.sum(used)
    rms = jnp.sqrt(jnp.sum(jnp.where(used,fit.residual**2,0)) / n_thermal)
    background_residual = jnp.where(used, y - operator.forward(prior), 0.)
    omb = jnp.sum(background_residual) / n_thermal
    oma = jnp.sum(jnp.where(used, fit.residual, 0)) / n_thermal
    rms_omb = jnp.sqrt(jnp.sum(background_residual**2) / n_thermal)
    identified = jnp.sum(fit.active_controls & (variance < .9**2 * prior_variance))
    diagnostics = jnp.asarray((omb, oma, rms, fit.dfs, fit.observations_used, fit.iterations, fit.background_cost,
                               fit.cost, rms_omb, identified, adopted))
    diagnostics = jnp.where(valid, diagnostics, jnp.nan)
    diagnostics = diagnostics.at[4].set(jnp.where(valid_input & no_obs,0.,diagnostics[4]))
    products = (bg_temperature, temperature, jnp.where(valid, jnp.concatenate((sd, control_sd)), jnp.nan),
                jnp.concatenate((flag[None], diagnostics)))
    if eb or optical_count:
        foreground = fit.analysis if eb else surface_controls.at[2].set(fit.analysis[-1])
        background = jnp.where(valid_input, prior if eb else surface_controls, jnp.nan)
        analyzed = jnp.where(adopted, foreground, background)
        products += (background, jnp.where(valid, analyzed, jnp.nan))
    if eb:
        diag = state.nodes.diagnostics
        flux = jnp.stack([field[-1] for field in (diag.net_radiation, diag.sensible, diag.latent, diag.ground)])
        products += (jnp.where(adopted, flux, jnp.nan),)
    if joint:
        has_solution = adopted & (fit.converged | fit.updated) & jnp.all(jnp.isfinite(temperature))
        values = jnp.concatenate((fit.analysis[-1:], temperature, fit.analysis[:2]))
        products += (jnp.where(has_solution, values, jnp.nan),)
    return temperature, products, adopted
