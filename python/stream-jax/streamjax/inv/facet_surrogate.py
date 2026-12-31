"""FacetEB hsml ensemble inference with named outputs and differentiable physical parameters."""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from streamjax.inv.operator import ForwardOperator, Quantity


@dataclass(frozen=True)
class FacetSurrogate:
    """Saved ensemble in checkpoint parameter and observation order. All members share physical output
    scalers.
    """
    parameters: tuple
    observations: tuple
    lower: jax.Array
    upper: jax.Array
    logarithmic: jax.Array
    skip: jax.Array
    layers: tuple
    y_mean: jax.Array
    y_std: jax.Array

    def to_unit(self, physical):
        """Map physical controls on the trailing axis to training coordinates, applying the saved
        logarithmic flags.
        Values outside the saved bounds extrapolate beyond [0, 1].
        """
        value = jnp.asarray(physical)
        # Keep the inactive log branch finite for offsets whose bounds can be negative.
        def transform(x):
            return jnp.where(self.logarithmic,jnp.log(jnp.where(self.logarithmic,x,1.)),x)
        low = transform(self.lower)
        return (transform(value)-low)/(transform(self.upper)-low)

    def mean_and_spread(self, u):
        """Physical mean and population standard deviation. Input has final axis normalized parameters."""
        u = jnp.asarray(u)
        if u.ndim == 0 or u.shape[-1] != len(self.parameters):
            raise ValueError("expected a trailing axis in saved parameter order")
        z = 2.*u-1.
        # Broadcasting leaves all leading input axes available for scenes/batches.
        def member(skip,layers):
            hidden = z
            for weight,bias in layers[:-1]:
                hidden = jax.nn.silu(hidden @ weight.T + bias)
            weight,bias = layers[-1]
            return z @ skip.T + hidden @ weight.T + bias
        standardized = jax.vmap(member)(self.skip,self.layers)
        mean = standardized.mean(axis=0)
        variance = ((standardized-mean)**2).mean(axis=0)
        # A one-member or coincident ensemble has zero spread and zero sensitivity.
        spread = jnp.where(variance>0.,jnp.sqrt(jnp.where(variance>0.,variance,1.)),0.)
        return mean*self.y_std+self.y_mean, spread*self.y_std

    def operator(self, *, coordinates="physical", residual_correction=None):
        """Return physical-unit predictions, optionally adding fixed (reference minus predicted) residuals."""
        if coordinates not in ("physical","unit"):
            raise ValueError("coordinates must be 'physical' or 'unit'")
        parameters = self.parameters if coordinates=="physical" else tuple(
            Quantity(p.name,"1","Normalized hsml coordinate") for p in self.parameters)
        correction = 0.
        if residual_correction is not None:
            correction = jnp.asarray(residual_correction)
            if correction.shape != (len(self.observations),):
                raise ValueError("residual_correction must be a physical offset for each observation")
            correction = jax.lax.stop_gradient(correction)
        # 在集成均值上叠加校正量，不把离散度当作预测值。
        def predict(value):
            u = self.to_unit(value) if coordinates=="physical" else value
            return self.mean_and_spread(u)[0] + correction
        return ForwardOperator(parameters,self.observations,predict,gradient="autodiff")


def load_facet_surrogate(path):
    """Load arrays exported by python/stream-sim/export_streamjax.py without PyTorch or pickle."""
    with np.load(path,allow_pickle=False) as data:
        if data["format"].item() != "streamjax.hsml.v1":
            raise ValueError("unknown FacetEB surrogate format")
        pn, on, units = (tuple(data[k].tolist()) for k in ("parameter_names","observation_names","units"))
        if not pn or not on or len(pn)!=len(set(pn)) or len(on)!=len(set(on)) or len(units)!=len(pn):
            raise ValueError("invalid surrogate quantity names or units")
        dt = data["depth"].item()
        if not isinstance(dt,int) or dt<0:
            raise ValueError("invalid MLP depth")
        # 读取浮点参数并检查其表示。
        def floating(name):
            value = data[name]
            if value.dtype.kind not in "if" or not np.isfinite(value).all():
                raise ValueError(f"nonfinite or nonnumeric surrogate field {name}")
            return value
        lower,upper = (floating(k) for k in ("lower","upper"))
        logarithmic = data["logarithmic"]
        if (lower.shape!=(len(pn),) or upper.shape!=lower.shape or logarithmic.shape!=lower.shape
                or logarithmic.dtype.kind!="b" or np.any(upper<=lower) or np.any(logarithmic & (lower<=0))):
            raise ValueError("invalid surrogate parameter bounds")
        if "bsm_smc" in pn:
            i = pn.index("bsm_smc")
            if units[i] == "%":
                import warnings
                warnings.warn("Legacy bsm_smc limits converted from % to m3/m3; model coordinates unchanged",
                              UserWarning, stacklevel=2)
                lower, upper = lower.astype(float), upper.astype(float)
                lower[i] /= 100.0
                upper[i] /= 100.0
                units = (*units[:i], "m3/m3", *units[i+1:])
            if units[i] != "m3/m3" or not 0.0 <= lower[i] < upper[i] <= 1.0:
                raise ValueError("invalid bsm_smc units or bounds; expected [0, 1] m3/m3")
        skip = floating("skip")
        if skip.ndim!=3 or skip.shape[1:]!=(len(on),len(pn)) or not len(skip):
            raise ValueError("invalid linear skip dimensions")
        mean,std = (floating(k) for k in ("y_mean","y_std"))
        if mean.shape!=(len(on),) or std.shape!=mean.shape or np.any(std<0):
            raise ValueError("invalid output normalization")
        width = len(pn)
        layers = []
        for i in range(dt+1):
            w,b = floating(f"weight_{i}"),floating(f"bias_{i}")
            if (w.ndim!=3 or w.shape[0]!=len(skip) or w.shape[-1]!=width or w.shape[1]<1
                    or b.shape!=w.shape[:2]):
                raise ValueError(f"invalid surrogate layer {i}")
            width = w.shape[1]
            layers.append((jnp.asarray(w),jnp.asarray(b)))
        if width!=len(on):
            raise ValueError("output layer disagrees with observation count")
    # 将输出名称与单位绑定为可查询的物理量。
    def quantity(name):
        field=name.rsplit(".",1)[-1]
        unit = "K" if field in ("T","Tsun","Tsh") else "W m-2" if field in ("Rn","LE","H","G") else ""
        return Quantity(name,unit)
    return FacetSurrogate(tuple(Quantity(n,u) for n,u in zip(pn,units)), tuple(map(quantity,on)),
                          *map(jnp.asarray,(lower,upper,logarithmic,skip)),tuple(layers),jnp.asarray(mean),jnp.asarray(std))
