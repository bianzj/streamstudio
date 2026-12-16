#ifndef VOXEL_EB_SPECTRUM_H
#define VOXEL_EB_SPECTRUM_H
// Energy-balance spectral invariant, used both to normalize the transport
// field and to reconstruct each sensor band's collided illumination.
float leafSpectralInvariant(float albedo, float recollision)
{
    float w = clamp(albedo, 0.0f, 1.0f);
    return w / (1.0f - min(recollision * w, 0.9f));
}

// The last shortwave group carries the solar component of MWIR bands.
int imageEnvironmentBand(float wavelength)
{
    float nm = wavelength <= 2.5f ? wavelength * 1000.0f : wavelength;
    if(nm <= 2500.0f) return clamp(int(round(nm - 400.0f)), 0, 2000);
    float um = wavelength > 50.0f ? wavelength * 0.001f : wavelength;
    return (um > 2.5f && um < 6.0f) ? 2000 : -1;
}
#endif
