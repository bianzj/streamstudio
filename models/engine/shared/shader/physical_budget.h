// Common surface energy account (C++/GLSL). Fluxes in W m^-2 must already
// refer to the same area. H and LE are outward; G includes conduction OR
// storage, not both for the same reservoir. Sources add heat; sinks remove it.
// Pixel kernels instantiate this header inside separate double and AD namespaces.
#if !defined(STREAM_PHYSICAL_BUDGET_H) || defined(STREAM_BUDGET_LATENT_FIRST)
#ifndef STREAM_BUDGET_LATENT_FIRST
#define STREAM_PHYSICAL_BUDGET_H
#endif

// Keep the arithmetic order of the pixel forward and Jacobian evaluations.
#ifdef STREAM_BUDGET_LATENT_FIRST
#define STREAM_BUDGET_RESULT (net + source - latent - sensible - storage - sink)
#else
#define STREAM_BUDGET_RESULT (net + source - sensible - latent - storage - sink)
#endif

#ifdef __cplusplus
template<class N, class H, class LE, class G, class Q, class P>
inline auto streamBudgetResidual(N net, H sensible, LE latent, G storage, Q source, P sink)
{
    return STREAM_BUDGET_RESULT;
}
#else
float streamBudgetResidual(float net, float sensible, float latent, float storage, float source, float sink)
{
    return STREAM_BUDGET_RESULT;
}
#ifdef STREAM_BUDGET_FP64
double streamBudgetResidual(double net, double sensible, double latent, double storage, double source, double sink)
{
    return STREAM_BUDGET_RESULT;
}
#endif
#endif
#undef STREAM_BUDGET_RESULT
#endif
