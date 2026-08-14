"""
Load or create spectra data from a few difference sources into numpy arrays.
"""


import numpy as np

import refractiveindex

import colour
from colour.colorimetry import SpectralDistribution

# global?
spectral_shape = colour.SPECTRAL_SHAPE_DEFAULT

def refractive_index(shelf="3d", book="glass", page="soda-lime-clear"):
    ior = refractiveindex.RefractiveIndexMaterial(shelf=shelf, book=book, page=page)
    return ior.get_refractive_index(spectral_shape.wavelengths)

def extinction_coefficient(shelf="3d", book="glass", page="soda-lime-clear"):
    ior = refractiveindex.RefractiveIndexMaterial(shelf=shelf, book=book, page=page)
    return ior.get_extinction_coefficient(spectral_shape.wavelengths)

def sd_align(sd: SpectralDistribution) -> np.ndarray:
    """
    ensures all the spectra are the same shape and range, does return the numpy array of values
    """
    return sd.copy().align(spectral_shape).values

def list_emissions():
    keys = list(colour.colorimetry.SDS_ILLUMINANTS.keys())
    keys.extend(list(colour.colorimetry.SDS_LIGHT_SOURCES))
    return keys

def emission_spectra(key="D65") -> np.ndarray:
    # TODO: maybe join
    # we should also normalize them to some sum or at least have a intensity slider
    if type(key) == int:
        return monochromatic(key)
    if key in colour.colorimetry.SDS_ILLUMINANTS:
        spectra = colour.colorimetry.SDS_ILLUMINANTS[key]
    elif key in colour.colorimetry.SDS_LIGHT_SOURCES:
        spectra = colour.colorimetry.SDS_LIGHT_SOURCES[key]
    else:
        raise KeyError(f"{key} not found in either dataset")
    return sd_align(spectra)

def reflectance_spectra(key="green", checker="ColorChecker N Ohta") -> np.ndarray:
    spectra = colour.SDS_COLOURCHECKERS[checker][key]
    return sd_align(spectra)

def constant_spectra(value=1.0) -> np.ndarray:
    spec = colour.colorimetry.sd_constant(k=value, shape=spectral_shape)
    return sd_align(spec)


def matching_function(key="x", cmf="CIE 1931 2 Degree Standard Observer"):
    raw_cmfs = colour.MSDS_CMFS[cmf].to_sds()
    relevant_cmf = raw_cmfs["xyz".index(key)]
    return sd_align(relevant_cmf)

def matching_function_sum(cmf="CIE 1931 2 Degree Standard Observer"):
    raw_cmfs = colour.MSDS_CMFS[cmf]
    aligned_cmfs = sd_align(raw_cmfs)
    return aligned_cmfs.sum(axis=1)

def monochromatic(wavelength=555, strength=10.0, width=5) -> np.ndarray:
    """
    very simply "monochromatic" spectra. has defaults for strength and width
    """
    vals = np.zeros(shape=spectral_shape.wavelengths.shape)
    idx = int(wavelength - spectral_shape.start)
    vals[idx-width:idx+width] = strength
    return vals


if __name__ == "__main__":
    print(refractive_index(page="soda-lime-green").shape)
    print(emission_spectra("D65").shape)
    print(reflectance_spectra("yellow").shape)
    print(matching_function("x").shape)
    print(list_emissions())

