"""Portable reference from hsml Net/Surrogate, checked in its original parameter order."""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from streamjax.inv.facet_surrogate import load_facet_surrogate


# 按原始参数顺序核对代理预测及其雅可比。
def verify_reference(directory):
    with jax.experimental.enable_x64(), np.load(directory/'torch_reference.npz') as ref:
        model=load_facet_surrogate(directory/'ensemble.npz')
        u=jnp.asarray(ref['u'])
        mean,spread=jax.jit(model.mean_and_spread)(u)
        np.testing.assert_allclose(mean,ref['mean'],rtol=1e-10,atol=3e-10)
        np.testing.assert_allclose(spread,ref['spread'],rtol=1e-10,atol=3e-10)
        unit=model.operator(coordinates='unit')
        tangent=jax.jit(jax.vmap(jax.jacfwd(unit.forward)))(u)
        reverse=jax.jit(jax.vmap(unit.evaluate_jacobian))(u)
        np.testing.assert_allclose(tangent,ref['jacobian'],rtol=2e-10,atol=1e-9)
        np.testing.assert_allclose(reverse,tangent,rtol=2e-10,atol=1e-9)
        lo,hi,log=np.asarray(model.lower),np.asarray(model.upper),np.asarray(model.logarithmic)
        theta=np.asarray(u)*(hi-lo)+lo
        theta[:,log]=lo[log]*np.exp(np.asarray(u)[:,log]*np.log(hi[log]/lo[log]))
        du_dtheta=np.broadcast_to(1./(hi-lo),theta.shape).copy()
        du_dtheta[:,log]=1./(theta[:,log]*np.log(hi[log]/lo[log]))
        bias=np.linspace(-1.,1.,len(model.observations))
        corrected=model.operator(residual_correction=bias)
        np.testing.assert_allclose(jax.jit(corrected.forward)(theta),ref['mean']+bias,rtol=1e-10,atol=3e-10)
        native_physical=ref['jacobian']*du_dtheta[:,None,:]
        np.testing.assert_allclose(jax.jit(jax.vmap(corrected.evaluate_jacobian))(theta), native_physical,
                                   rtol=2e-10,atol=1e-9)
        return np.max(np.abs(mean-ref['mean'])),np.max(np.abs(spread-ref['spread'])),np.max(np.abs(tangent-ref['jacobian']))


# 使用随测试分发的 hsml 集成参照。
def test_hsml_ensemble():
    verify_reference(Path(__file__).with_name('hsml_fixture'))


# 覆盖成员重合和模型边界定义异常。
def test_malformed_and_coincident_ensemble(tmp_path):
    folder=Path(__file__).with_name('hsml_fixture')
    with np.load(folder/'ensemble.npz') as saved:
        fields=dict(saved)
    for k in fields:
        if k=='skip' or k.startswith(('weight_','bias_')):
            fields[k]=fields[k][:1]
    path=tmp_path/'one.npz'
    np.savez(path,**fields)
    model=load_facet_surrogate(path)
    u=jnp.full(len(model.parameters),.4)
    np.testing.assert_array_equal(model.mean_and_spread(u)[1],0.)
    np.testing.assert_array_equal(jax.jacrev(lambda v:model.mean_and_spread(v)[1])(u),0.)
    fields['upper']=fields['lower']
    np.savez(path,**fields)
    with pytest.raises(ValueError,match='bounds'):
        load_facet_surrogate(path)
